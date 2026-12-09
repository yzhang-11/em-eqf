# Modified Mamba2 to use temporal rotary embeddings as noted in our paper
# ref: https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py

import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange, repeat

try:
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
except ImportError:
    causal_conv1d_fn, causal_conv1d_update = None, None

try:
    from causal_conv1d.causal_conv1d_varlen import causal_conv1d_varlen_states
except ImportError:
    causal_conv1d_varlen_states = None

try:
    from mamba_ssm.ops.triton.selective_state_update import selective_state_update
except ImportError:
    selective_state_update = None

from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated

from mamba_ssm.distributed.tensor_parallel import ColumnParallelLinear, RowParallelLinear
from mamba_ssm.distributed.distributed_utils import all_reduce, reduce_scatter

from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from mamba_ssm.ops.triton.ssd_combined import mamba_split_conv1d_scan_combined
from huggingface_hub import PyTorchModelHubMixin
from src.models.layers.lora import LoRALinear
from src.models.mha.rotary_embedding_time import RotaryEmbeddingTime


class _IdentityCausalDepthwiseConv1d(nn.Conv1d):
    def reset_parameters(self):
        # The last tap sees the current token. Avoid random draws so the other
        # parameters have the same initialization as when convolution is off.
        nn.init.zeros_(self.weight)
        nn.init.ones_(self.weight[..., -1])
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class Mamba2Rotary(nn.Module, PyTorchModelHubMixin):
    def __init__(
        self,
        d_model,
        d_state=128,
        d_conv=4,
        conv_init=None,
        expand=2,
        headdim=64,
        d_ssm=None,  # If not None, we only apply SSM on this many dimensions, the rest uses gated MLP
        ngroups=1,
        A_init_range=(1, 16),
        D_has_hdim=False,
        rmsnorm=True,
        norm_before_gate=False,
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        dt_limit=(0.0, float("inf")),
        bias=False,
        conv_bias=True,
        # Fused kernel and sharding options
        chunk_size=256,
        layer_idx=None,  # Absorb kwarg for general module
        process_group=None,
        sequence_parallel=True,
        rotary_emb_base=10000.0,
        rotary_emb_interleaved=False,
        rotary_emb_scale_base=None,
        device=None,
        dtype=None,
        use_conv=True,
        lora=None,
        **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.conv_init = conv_init
        self.expand = expand
        self.process_group = process_group
        self.sequence_parallel = sequence_parallel
        self.world_size = 1 if process_group is None else process_group.size()
        self.local_rank = 0 if process_group is None else process_group.rank()
        self.d_inner = (self.expand * self.d_model) // self.world_size
        assert self.d_inner * self.world_size == self.expand * self.d_model
        self.headdim = headdim
        self.d_ssm = self.d_inner if d_ssm is None else d_ssm // self.world_size
        assert ngroups % self.world_size == 0
        self.ngroups = ngroups // self.world_size
        assert self.d_ssm % self.headdim == 0
        self.nheads = self.d_ssm // self.headdim
        self.D_has_hdim = D_has_hdim
        self.rmsnorm = rmsnorm
        self.norm_before_gate = norm_before_gate
        self.dt_limit = dt_limit
        self.activation = "silu"
        # Use the same SiLU kernel as the no-conv path for identity initialization.
        self.conv_activation = None if conv_init == "identity" else self.activation
        self.chunk_size = chunk_size
        self.layer_idx = layer_idx
        self.use_conv = use_conv

        # Order: [z, x, B, C, dt]
        d_in_proj = 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.nheads
        projection_cls = nn.Linear
        if lora is not None:
            if self.process_group is not None:
                raise ValueError("Mamba2Rotary LoRA requires unsharded projections")
            projection_cls = partial(LoRALinear, **lora)
        if self.process_group is None:
            self.in_proj = projection_cls(self.d_model, d_in_proj, bias=bias, **factory_kwargs)
        else:
            self.in_proj = ColumnParallelLinear(self.d_model, d_in_proj * self.world_size, bias=bias,
                                                process_group=self.process_group, sequence_parallel=self.sequence_parallel,
                                                **factory_kwargs)
        if self.use_conv:
            conv_dim = self.d_ssm + 2 * self.ngroups * self.d_state
            conv_cls = _IdentityCausalDepthwiseConv1d if conv_init == "identity" else nn.Conv1d
            self.conv1d = conv_cls(
                in_channels=conv_dim,
                out_channels=conv_dim,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=conv_dim,
                padding=d_conv - 1,
                **factory_kwargs,
            )
            if conv_init is not None and conv_init != "identity":
                if isinstance(conv_init, str):
                    raise ValueError("conv_init must be None, a numeric uniform range, or 'identity'")
                nn.init.uniform_(self.conv1d.weight, -self.conv_init, self.conv_init)
        else:
            self.conv1d = None

        self.act = nn.SiLU()

        # Initialize log dt bias
        dt = torch.exp(
            torch.rand(self.nheads, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        dt = torch.clamp(dt, min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        # Just to be explicit. Without this we already don't put wd on dt_bias because of the check
        # name.endswith("bias") in param_grouping.py
        self.dt_bias._no_weight_decay = True

        assert A_init_range[0] > 0 and A_init_range[1] >= A_init_range[0]
        A = torch.empty(self.nheads, dtype=torch.float32, device=device).uniform_(*A_init_range)
        A_log = torch.log(A).to(dtype=dtype)
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True

        # D "skip" parameter
        self.D = nn.Parameter(torch.ones(self.d_ssm if self.D_has_hdim else self.nheads, device=device))
        self.D._no_weight_decay = True

        if self.rmsnorm:
            assert RMSNormGated is not None
            self.norm = RMSNormGated(self.d_ssm, eps=1e-5, norm_before_gate=self.norm_before_gate,
                                     group_size=self.d_ssm // ngroups, **factory_kwargs)

        if self.process_group is None:
            self.out_proj = projection_cls(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        else:
            self.out_proj = RowParallelLinear(self.d_inner * self.world_size, self.d_model, bias=bias,
                                              process_group=self.process_group, sequence_parallel=self.sequence_parallel,
                                              **factory_kwargs)
        
        self.rotary_emb_dim = d_state//2
        if self.rotary_emb_dim > 0:
            assert RotaryEmbeddingTime is not None, "rotary requires flash_attn to be installed"
            self.rotary_emb = RotaryEmbeddingTime(
                self.rotary_emb_dim,
                base=rotary_emb_base,
                interleaved=rotary_emb_interleaved,
                device=device,
                scale_base=rotary_emb_scale_base,
            )

    def forward(self, u, times, seqlen=None, seq_idx=None, cu_seqlens=None, inference_params=None, input_mask=None):
        """
        u: (batch, seqlen, hidden_dim) if seqlen=None.
            If seqlen is not None, u is (batch * seqlen, hidden_dim). This is so that when we
            split u during sequence parallel, we split the batch * seqlen dimension
            (in case batch is small).
        Returns: same shape as u
        """
        seqlen_offset = (
            0
            if inference_params is None
            else (
                inference_params.lengths_per_sample
                if inference_params.lengths_per_sample is not None
                else inference_params.seqlen_offset
            )
        )
        rotary_max_seqlen = inference_params.max_seqlen if inference_params is not None else None   
        # print(f"seqlen_offset {seqlen_offset}, rotary_max_seqlen {rotary_max_seqlen}")
    
            
        seqlen_og = seqlen
        if seqlen is None:
            batch, seqlen, dim = u.shape
        else:
            batch_seqlen, dim = u.shape
            batch = batch_seqlen // seqlen

        conv_state, ssm_state = None, None
        if inference_params is not None:
            inference_batch = cu_seqlens.shape[0] - 1 if cu_seqlens is not None else batch
            conv_state, ssm_state = self._get_states_from_cache(inference_params, inference_batch)
            if inference_params.seqlen_offset > 0:
                # The states are updated inplace
                out, _, _ = self.step(
                    u, conv_state, ssm_state, times, rotary_max_seqlen=rotary_max_seqlen,
                    seqlen_offset=seqlen_offset, input_mask=input_mask,
                )
                return out
            
        zxbcdt = self.in_proj(u)  # (B, L, d_in_proj) or (B * L, d_in_proj)
        if seqlen_og is not None:
            zxbcdt = rearrange(zxbcdt, "(b l) d -> b l d", l=seqlen)
        # If the model is loaded in fp16, without the .float() here, A might be -inf
        A = -torch.exp(self.A_log.float())  # (nheads) or (d_inner, d_state)
        dt_limit_kwargs = {} if self.dt_limit == (0.0, float("inf")) else dict(dt_limit=self.dt_limit)
       
        d_mlp = (zxbcdt.shape[-1] - 2 * self.d_ssm - 2 * self.ngroups * self.d_state - self.nheads) // 2
        z0, x0, z, xBC, dt = torch.split(
            zxbcdt,
            [d_mlp, d_mlp, self.d_ssm, self.d_ssm + 2 * self.ngroups * self.d_state, self.nheads],
            dim=-1
        )
        if self.use_conv:
            if conv_state is not None:
                if cu_seqlens is None:
                    # If we just take xBC[:, :, -self.d_conv :], it will error if seqlen < self.d_conv
                    # Instead F.pad will pad with zeros if seqlen < self.d_conv, and truncate otherwise.
                    xBC_t = rearrange(xBC, "b l d -> b d l")
                    conv_state.copy_(F.pad(xBC_t, (self.d_conv - xBC_t.shape[-1], 0)))  # Update state (B D W)
                else:
                    assert causal_conv1d_varlen_states is not None, "varlen inference requires causal_conv1d package"
                    assert batch == 1, "varlen inference only supports batch dimension 1"
                    conv_varlen_states = causal_conv1d_varlen_states(
                        xBC.squeeze(0), cu_seqlens, state_len=conv_state.shape[-1]
                    )
                    conv_state.copy_(conv_varlen_states)
            assert self.activation in ["silu", "swish"]
            if causal_conv1d_fn is None or self.activation not in ["silu", "swish"]:
                assert seq_idx is None, "varlen conv1d requires the causal_conv1d package"
                xBC = self.act(
                    self.conv1d(xBC.transpose(1, 2)).transpose(1, 2)[:, :-(self.d_conv - 1)]
                )  # (B, L, self.d_ssm + 2 * ngroups * d_state)
            else:
                xBC = causal_conv1d_fn(
                    xBC.contiguous().transpose(1, 2),
                    rearrange(self.conv1d.weight, "d 1 w -> d w"),
                    bias=self.conv1d.bias,
                    activation=self.conv_activation,
                    seq_idx=seq_idx,
                ).transpose(1, 2)
                if self.conv_activation is None:
                    xBC = self.act(xBC)
        else:
            xBC = self.act(xBC)        
        
        x, B, C = torch.split(xBC, [self.d_ssm, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1)
        B =  rearrange(B, "b l (g n) -> b l g n", g=self.ngroups)
        C =  rearrange(C, "b l (g n) -> b l g n", g=self.ngroups)
        if self.rotary_emb_dim > 0:
            B, C = self.rotary_emb(
                B, C, times=times, seqlen_offset=seqlen_offset, max_seqlen=rotary_max_seqlen,
                valid_mask=input_mask,
            )
        assert not torch.isnan(B).any() and not torch.isnan(C).any(), "B or C contain NaN"
        y = mamba_chunk_scan_combined(
            rearrange(x, "b l (h p) -> b l h p", p=self.headdim),
            dt,
            A,
            B,
            C,
            chunk_size=self.chunk_size,
            D=rearrange(self.D, "(h p) -> h p", p=self.headdim) if self.D_has_hdim else self.D,
            z=rearrange(z, "b l (h p) -> b l h p", p=self.headdim) if not self.rmsnorm else None,
            dt_bias=self.dt_bias,
            dt_softplus=True,
            seq_idx=seq_idx,
            cu_seqlens=cu_seqlens,
            **dt_limit_kwargs,
            return_final_states=ssm_state is not None,
            return_varlen_states=cu_seqlens is not None and inference_params is not None,
        )
        if ssm_state is not None:
            y, last_state, *rest = y
            if cu_seqlens is None:
                ssm_state.copy_(last_state)
            else:
                varlen_states = rest[0]
                ssm_state.copy_(varlen_states)
        y = rearrange(y, "b l h p -> b l (h p)")
        if self.rmsnorm:
            y = self.norm(y, z)
        if d_mlp > 0:
            y = torch.cat([F.silu(z0) * x0, y], dim=-1)
        if seqlen_og is not None:
            y = rearrange(y, "b l d -> (b l) d")
        out = self.out_proj(y)
        return out

    def step(self, hidden_states, conv_state, ssm_state, times, rotary_max_seqlen, seqlen_offset, input_mask=None):
        dtype = hidden_states.dtype
        assert hidden_states.shape[1] == 1, "Only support decoding with 1 token at a time for now"
        projected = self.in_proj(hidden_states.squeeze(1))
        d_mlp = (projected.shape[-1] - 2*self.d_ssm - 2*self.ngroups*self.d_state - self.nheads)//2
        z0, x0, z, xBC, dt = torch.split(
            projected,
            [d_mlp, d_mlp, self.d_ssm, self.d_ssm + 2*self.ngroups*self.d_state, self.nheads],
            dim=-1,
        )
        if self.use_conv:
            if causal_conv1d_update is None:
                conv_state.copy_(torch.roll(conv_state, shifts=-1, dims=-1))
                conv_state[:, :, -1] = xBC
                xBC = torch.sum(conv_state * rearrange(self.conv1d.weight, "d 1 w -> d w"), dim=-1)
                if self.conv1d.bias is not None:
                    xBC = xBC + self.conv1d.bias
                xBC = self.act(xBC).to(dtype=dtype)
            else:
                xBC = causal_conv1d_update(
                    xBC, conv_state, rearrange(self.conv1d.weight, "d 1 w -> d w"),
                    self.conv1d.bias, self.conv_activation,
                )
                if self.conv_activation is None:
                    xBC = self.act(xBC)
        else:
            xBC = self.act(xBC).to(dtype=dtype)
        x, B, C = torch.split(
            xBC, [self.d_ssm, self.ngroups*self.d_state, self.ngroups*self.d_state], dim=-1,
        )
        B = rearrange(B, "b (g n) -> b g n", g=self.ngroups)
        C = rearrange(C, "b (g n) -> b g n", g=self.ngroups)
        # Both the native update and the fallback must see the same time-rotated
        # B/C. The explicit singleton is sequence length, not the group axis.
        if self.rotary_emb_dim > 0:
            B, C = self.rotary_emb(
                B.unsqueeze(1), C.unsqueeze(1), times=times,
                max_seqlen=rotary_max_seqlen, seqlen_offset=seqlen_offset, valid_mask=input_mask,
            )
            B, C = B.squeeze(1), C.squeeze(1)
        A = -torch.exp(self.A_log.float())
        D = (
            rearrange(self.D, "(h p) -> h p", p=self.headdim)
            if self.D_has_hdim else repeat(self.D, "h -> h p", p=self.headdim)
        )
        x_heads = rearrange(x, "b (h p) -> b h p", p=self.headdim)
        if selective_state_update is None:
            dt_effective = F.softplus(dt.float() + self.dt_bias.float()).clamp(*self.dt_limit)
            B_heads = B.repeat_interleave(self.nheads // self.ngroups, dim=1)
            C_heads = C.repeat_interleave(self.nheads // self.ngroups, dim=1)
            decay = torch.exp(dt_effective * A)
            write = dt_effective[..., None, None] * x_heads.float()[..., None] * B_heads.float()[:, :, None, :]
            ssm_state.copy_(ssm_state.float()*decay[..., None, None] + write)
            y = torch.einsum("bhpn,bhn->bhp", ssm_state.float(), C_heads.float())
            y = y + D.float().unsqueeze(0) * x_heads.float()
            y = rearrange(y.to(dtype), "b h p -> b (h p)")
            if not self.rmsnorm:
                y = y * self.act(z)
        else:
            # Preserve the fused softplus fast path for the standard unbounded
            # setting. A finite dt_limit must also apply during single steps.
            bounded = self.dt_limit != (0.0, float("inf"))
            if bounded:
                dt = F.softplus(dt.float() + self.dt_bias.float()).clamp(*self.dt_limit)
                # The current native update inspects dt_bias.stride even
                # without softplus, so supply a zero bias rather than None.
                dt_bias = torch.zeros_like(repeat(self.dt_bias, "h -> h p", p=self.headdim))
                dt_softplus = False
            else:
                dt_bias = repeat(self.dt_bias, "h -> h p", p=self.headdim)
                dt_softplus = True
            y = selective_state_update(
                ssm_state, x_heads,
                repeat(dt, "b h -> b h p", p=self.headdim),
                repeat(A, "h -> h p n", p=self.headdim, n=self.d_state).float(),
                B, C, D, z=rearrange(z, "b (h p) -> b h p", p=self.headdim) if not self.rmsnorm else None,
                dt_bias=dt_bias, dt_softplus=dt_softplus,
            )
            y = rearrange(y, "b h p -> b (h p)")
        if self.rmsnorm:
            y = self.norm(y, z)
        if d_mlp > 0:
            y = torch.cat([F.silu(z0)*x0, y], dim=-1)
        return self.out_proj(y).unsqueeze(1), conv_state, ssm_state


    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        device = self.out_proj.weight.device
        if self.use_conv:
            conv_dtype = self.conv1d.weight.dtype if dtype is None else dtype
            conv_state = torch.zeros(
                batch_size, self.d_conv, self.conv1d.weight.shape[0], device=device, dtype=conv_dtype
            ).transpose(1, 2)
        else:
            conv_state = None
        ssm_dtype = self.in_proj.weight.dtype if dtype is None else dtype
        ssm_state = torch.zeros(
            batch_size, self.nheads, self.headdim, self.d_state, device=device, dtype=ssm_dtype
        )
        return conv_state, ssm_state

    def _get_states_from_cache(self, inference_params, batch_size, initialize_states=False):
        assert self.layer_idx is not None
        if self.layer_idx not in inference_params.key_value_memory_dict:
            batch_shape = (batch_size,)
            if self.use_conv:
                conv_state = torch.zeros(
                    batch_size,
                    self.d_conv,
                    self.conv1d.weight.shape[0],
                    device=self.conv1d.weight.device,
                    dtype=self.conv1d.weight.dtype,
                ).transpose(1, 2)
            else:
                conv_state = None
            ssm_state = torch.zeros(
                batch_size,
                self.nheads,
                self.headdim,
                self.d_state,
                device=self.in_proj.weight.device,
                dtype=self.in_proj.weight.dtype,
            )
            inference_params.key_value_memory_dict[self.layer_idx] = (conv_state, ssm_state)
        else:
            conv_state, ssm_state = inference_params.key_value_memory_dict[self.layer_idx]
            # TODO: What if batch size changes between generation, and we reuse the same states?
            if initialize_states:
                if conv_state is not None:
                    conv_state.zero_()
                ssm_state.zero_()
        return conv_state, ssm_state

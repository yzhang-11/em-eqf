# Modify  MambaLMHeadModel into MambaModel to handle tpp tasks instead of lm tasks
# ref: https://github.com/state-spaces/mamba/blob/main/mamba_ssm/models/mixer_seq_simple.py

import math
from functools import partial
import json
import os
import copy

from collections import namedtuple

import torch
import torch.nn as nn

from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.modules.mamba_simple import Mamba
from src.models.mamba.mamba2_aligned import AlignedMamba2 as Mamba2
from src.models.mha.mha import MHA
from src.models.mamba.mamba_time import MambaTime
from src.models.mamba.mamba2_time import Mamba2Time  
from src.models.mamba.mamba2_rotary import Mamba2Rotary
from src.models.mha.mha_time import MHATime
from mamba_ssm.modules.mlp import GatedMLP
from src.models.mamba.block import Block
from mamba_ssm.utils.hf import load_config_hf, load_state_dict_hf

try:
    from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None


def create_block(
    d_model,
    d_intermediate,
    ssm_cfg=None,
    attn_layer_idx=None,
    attn_cfg=None,
    norm_epsilon=1e-5,
    rms_norm=False,
    residual_in_fp32=False,
    fused_add_norm=False,
    layer_idx=None,
    dropout_prob=0.0,
    device=None,
    dtype=None,
    use_residual=True,
):
    if ssm_cfg is None:
        ssm_cfg = {}
    if attn_layer_idx is None:
        attn_layer_idx = []
    if attn_cfg is None:
        attn_cfg = {}
    factory_kwargs = {"device": device, "dtype": dtype}
    if layer_idx not in attn_layer_idx:
        # Create a copy of the config to modify
        ssm_cfg = copy.deepcopy(ssm_cfg) if ssm_cfg is not None else {}
        ssm_layer = ssm_cfg.pop("layer", "Mamba1")
        if ssm_layer not in {"Mamba1", "Mamba2", "MambaTime","Mamba2Time","Mamba2Rotary","Mamba3Rotary","Mamba3EventTime"}:
            raise ValueError(f"Invalid ssm_layer: {ssm_layer}")
        mixer_map = {
            "Mamba1": Mamba,
            "Mamba2": Mamba2,
            "MambaTime": MambaTime,
            "Mamba2Time": Mamba2Time,
            "Mamba2Rotary": Mamba2Rotary,
        }
        if ssm_layer == "Mamba3Rotary":
            # Load Mamba-3 only when selected; older environments keep working.
            from src.models.mamba.mamba3_rotary import Mamba3Rotary
            mixer_map["Mamba3Rotary"] = Mamba3Rotary
        if ssm_layer == "Mamba3EventTime":
            from src.models.mamba.mamba3_event_time import Mamba3EventTime
            mixer_map["Mamba3EventTime"] = Mamba3EventTime
        mixer_cls = partial(mixer_map[ssm_layer], layer_idx=layer_idx, **ssm_cfg, **factory_kwargs)
    else:
        attn_cfg = copy.deepcopy(attn_cfg) if attn_cfg is not None else {}
        attn_layer = attn_cfg.pop("layer", "MHA")
        if attn_layer == "MHATime":
            mixer_cls = partial(MHATime, layer_idx=layer_idx, **attn_cfg, **factory_kwargs)
        else:
            mixer_cls = partial(MHA, layer_idx=layer_idx, **attn_cfg, **factory_kwargs)
    norm_cls = partial(
        nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon, **factory_kwargs
    )
    if d_intermediate == 0:
        mlp_cls = nn.Identity
    else:
        mlp_cls = partial(
            GatedMLP, hidden_features=d_intermediate, out_features=d_model, **factory_kwargs
        )
    block = Block(
        d_model,
        mixer_cls,
        mlp_cls,
        norm_cls=norm_cls,
        fused_add_norm=fused_add_norm,
        residual_in_fp32=residual_in_fp32,
        dropout_prob=dropout_prob,
        use_residual=use_residual,
    )
    block.layer_idx = layer_idx
    return block


# https://github.com/huggingface/transformers/blob/c28d04e9e252a1a099944e325685f14d242ecdcd/src/transformers/models/gpt2/modeling_gpt2.py#L454
def _init_weights(
    module,
    n_layer,
    initializer_range=0.02,  # Now only used for embedding layer.
    rescale_prenorm_residual=True,
    n_residuals_per_layer=1,  # Change to 2 if we have MLP
):
    if isinstance(module, nn.Linear):
        if module.bias is not None:
            if not getattr(module.bias, "_no_reinit", False):
                nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=initializer_range)

    if rescale_prenorm_residual:
        # Reinitialize selected weights subject to the OpenAI GPT-2 Paper Scheme:
        #   > A modified initialization which accounts for the accumulation on the residual path with model depth. Scale
        #   > the weights of residual layers at initialization by a factor of 1/√N where N is the # of residual layers.
        #   >   -- GPT-2 :: https://openai.com/blog/better-language-models/
        #
        # Reference (Megatron-LM): https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/model/gpt_model.py
        for name, p in module.named_parameters():
            if name in ["out_proj.weight", "fc2.weight"]:
                # Special Scaled Initialization --> There are 2 Layer Norms per Transformer Block
                # Following Pytorch init, except scale by 1/sqrt(2 * n_layer)
                # We need to reinit p since this code could be called multiple times
                # Having just p *= scale would repeatedly scale it down
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(n_residuals_per_layer * n_layer)


class MixerModel(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_layer: int,
        d_intermediate: int,
        input_dim: int,
        input_proj_type: str = "linear",  # "linear" or "mlp"
        input_proj_hidden: int | None = None,
        input_proj_activation: str = "gelu",
        input_proj_dropout: float = 0.0,
        input_init: str = "default",  # default | xavier_uniform | xavier_normal | kaiming_uniform | kaiming_normal | normal | uniform
        input_init_scale: float | None = None,
        ssm_cfg=None,
        attn_layer_idx=None,
        attn_cfg=None,
        norm_epsilon: float = 1e-5,
        rms_norm: bool = False,
        initializer_cfg=None,
        fused_add_norm=False,
        residual_in_fp32=False,
        dropout_prob: float = 0.0,
        device=None,
        dtype=None,
        use_residual: bool = True,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.use_residual = bool(use_residual)
        self.d_model = d_model
        self.input_init = input_init
        self.initializer_cfg = initializer_cfg if initializer_cfg is not None else {}
        self.input_init_scale = (
            input_init_scale
            if input_init_scale is not None
            else float(self.initializer_cfg.get("input_init_scale", 1.0))
        )
        # Build input projection: linear, MLP or tanh+linear
        if input_proj_type not in {"linear", "mlp", "tanh_linear"}:
            raise ValueError(f"Invalid input_proj_type: {input_proj_type}")
        self.input_proj_type = input_proj_type

        if input_proj_type == "linear":
            self.input_proj = nn.Linear(input_dim, d_model, **factory_kwargs)
        elif input_proj_type == "tanh_linear":
            # apply elementwise tanh to inputs, then a single linear projection
            self.input_proj = nn.Sequential(nn.Tanh(), nn.Linear(input_dim, d_model, **factory_kwargs))
        else:
            hidden_dim = input_proj_hidden if input_proj_hidden is not None else max(d_model, input_dim)
            if input_proj_activation == "gelu":
                act = nn.GELU()
            elif input_proj_activation == "relu":
                act = nn.ReLU()
            elif input_proj_activation == "silu":
                act = nn.SiLU()
            elif input_proj_activation == "tanh":
                act = nn.Tanh()
            else:
                raise ValueError(f"Unsupported input_proj_activation: {input_proj_activation}")
            dropout_layer = nn.Dropout(input_proj_dropout) if input_proj_dropout > 0 else nn.Identity()
            self.input_proj = nn.Sequential(
                nn.Linear(input_dim, hidden_dim, **factory_kwargs),
                act,
                dropout_layer,
                nn.Linear(hidden_dim, d_model, **factory_kwargs),
            )

        # Custom initialization for input projection if requested
        self._init_input_projection(
            self.input_proj,
            method=self.input_init,
            scale=self.input_init_scale,
        )
        self.dropout = nn.Dropout(dropout_prob) if dropout_prob > 0 else nn.Identity()
        # We change the order of residual and layer norm:
        # Instead of LN -> Attn / MLP -> Add, we do:
        # Add -> LN -> Attn / MLP / Mixer, returning both the residual branch (output of Add) and
        # the main branch (output of MLP / Mixer). The model definition is unchanged.
        # This is for performance reason: we can fuse add + layer_norm.
        self.fused_add_norm = fused_add_norm
        if self.fused_add_norm:
            if layer_norm_fn is None or rms_norm_fn is None:
                raise ImportError("Failed to import Triton LayerNorm / RMSNorm kernels")

        self.layers = nn.ModuleList(
            [
                create_block(
                    d_model,
                    d_intermediate=d_intermediate,
                    ssm_cfg=ssm_cfg,
                    attn_layer_idx=attn_layer_idx,
                    attn_cfg=attn_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    layer_idx=i,
                    dropout_prob=dropout_prob,
                    use_residual=self.use_residual,
                    **factory_kwargs,
                )
                for i in range(n_layer)
            ]
        )

        self.norm_f = (nn.LayerNorm if not rms_norm else RMSNorm)(
            d_model, eps=norm_epsilon, **factory_kwargs
        )

        self.apply(
            partial(
                _init_weights,
                n_layer=n_layer,
                **(initializer_cfg if initializer_cfg is not None else {}),
                n_residuals_per_layer=1 if d_intermediate == 0 else 2,  # 2 if we have MLP
            )
        )

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return {
            i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
            for i, layer in enumerate(self.layers)
        }

    def forward(self, features=None, inference_params=None, *, inputs_embeds=None, **mixer_kwargs):
        """Encode event features or a sequence already in the model's embedding space."""
        if (features is None) == (inputs_embeds is None):
            raise ValueError("Pass exactly one of features and inputs_embeds")
        hidden_states = self.input_proj(features) if inputs_embeds is None else inputs_embeds
        hidden_states = self.dropout(hidden_states)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(
                hidden_states, residual, inference_params=inference_params, **mixer_kwargs
            )
        if not self.fused_add_norm:
            residual = (hidden_states + residual) if residual is not None else hidden_states
            hidden_states = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
        else:
            # Set prenorm=False here since we don't need the residual
            hidden_states = layer_norm_fn(
                hidden_states,
                self.norm_f.weight,
                self.norm_f.bias,
                eps=self.norm_f.eps,
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
                is_rms_norm=isinstance(self.norm_f, RMSNorm)
            )
        return hidden_states

    def _init_input_projection(self, module: nn.Module, method: str, scale: float = 1.0):
        """Initialize `Linear` weights in input projection with controllable dispersion.
        - method: default | xavier_uniform | xavier_normal | kaiming_uniform | kaiming_normal | normal | uniform
        - scale: scaling factor to increase/decrease weight dispersion
          * for `normal`/`uniform`, it changes `std` or `bound`
          * for `xavier_*`/`kaiming_*`/`default`, it multiplies weights after init
        For `normal` and `uniform`, `initializer_cfg.initializer_range` is used as a base value when provided.
        """
        if method is None or method == "default":
            if scale != 1.0:
                if isinstance(module, nn.Linear):
                    with torch.no_grad():
                        module.weight.mul_(scale)
                else:
                    for m in module.modules():
                        if isinstance(m, nn.Linear):
                            with torch.no_grad():
                                m.weight.mul_(scale)
            return

        def _init_linear(m: nn.Linear):
            applied_inside_scale = False
            if method == "xavier_uniform":
                nn.init.xavier_uniform_(m.weight)
            elif method == "xavier_normal":
                nn.init.xavier_normal_(m.weight)
            elif method == "kaiming_uniform":
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
            elif method == "kaiming_normal":
                nn.init.kaiming_normal_(m.weight, a=math.sqrt(5))
            elif method == "normal":
                std = float(self.initializer_cfg.get("initializer_range", 0.02))
                nn.init.normal_(m.weight, mean=0.0, std=std * float(scale))
                applied_inside_scale = True
            elif method == "uniform":
                bound = float(self.initializer_cfg.get("initializer_range", 0.02))
                nn.init.uniform_(m.weight, a=-bound * float(scale), b=bound * float(scale))
                applied_inside_scale = True
            else:
                raise ValueError(f"Unsupported input_init method: {method}")

            if scale != 1.0 and not applied_inside_scale:
                with torch.no_grad():
                    m.weight.mul_(float(scale))

            if m.bias is not None and not getattr(m.bias, "_no_reinit", False):
                nn.init.zeros_(m.bias)

        if isinstance(module, nn.Linear):
            _init_linear(module)
        else:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    _init_linear(m)
    

class MambaModel(nn.Module):

    def __init__(
        self,
        config: MambaConfig,
        initializer_cfg=None,
        device=None,
        dtype=None,
    ) -> None:
        self.config = config
        d_model = config.d_model
        n_layer = config.n_layer
        d_intermediate = config.d_intermediate
        ssm_cfg = config.ssm_cfg
        attn_layer_idx = config.attn_layer_idx
        attn_cfg = config.attn_cfg
        rms_norm = config.rms_norm
        residual_in_fp32 = config.residual_in_fp32
        fused_add_norm = config.fused_add_norm
        factory_kwargs = {"device": device, "dtype": dtype}

        super().__init__()

        self.backbone = MixerModel(
            d_model=d_model,
            n_layer=n_layer,
            d_intermediate=d_intermediate,
            ssm_cfg=ssm_cfg,
            attn_layer_idx=attn_layer_idx,
            attn_cfg=attn_cfg,
            rms_norm=rms_norm,
            initializer_cfg=initializer_cfg,
            fused_add_norm=fused_add_norm,
            residual_in_fp32=residual_in_fp32,
            **factory_kwargs,
        )

        # Initialize weights and apply final processing
        self.apply(
            partial(
                _init_weights,
                n_layer=n_layer,
                **(initializer_cfg if initializer_cfg is not None else {}),
            )
        )


    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return self.backbone.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)

    def forward(self, features, inference_params=None, num_last_tokens=0, **mixer_kwargs):
        """
        "position_ids" is just to be compatible with Transformer generation. We don't use it.
        num_last_tokens: if > 0, only return the logits for the last n tokens
        """
        hidden_states = self.backbone(features, inference_params=inference_params, **mixer_kwargs)
        if num_last_tokens > 0:
            hidden_states = hidden_states[:, -num_last_tokens:]
        return hidden_states


class MixerModelWrapper(nn.Module):
    def __init__(self, encoder, input_adapter, device):
        super().__init__()
        self.encoder = encoder.to(device)
        self.input_adapter = input_adapter 
        self.device = device

    def _prepare_inputs(self, batch, input_adapter=None):
        assert batch.device == self.device, f"Input tensor on {batch.device}, but model on {self.device}"
        batch = batch.to(self.device)
        adapter = self.input_adapter if input_adapter is None else input_adapter
        inputs = adapter(batch)
        inputs["features"] = inputs["features"].to(dtype=next(self.encoder.parameters()).dtype)
        return inputs

    def forward(self, batch, inference_params=None, *, input_adapter=None):
        inputs = self._prepare_inputs(batch, input_adapter)
        out = self.encoder(**inputs, inference_params=inference_params)
        if "non_pad_mask" in inputs:
            non_pad_mask = inputs["non_pad_mask"]
            out = out * non_pad_mask
            return out, non_pad_mask, None
        return out
    

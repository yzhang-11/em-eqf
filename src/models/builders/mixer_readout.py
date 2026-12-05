"""Assemble the encoder wrapper and readout shared by the two Mixer task heads."""

from src.models.extractors.attn_pool_with_time import AttentionPoolingWithTimeExtractor
from src.models.extractors.attn_time_biased import TimeAwareAttnPool
from src.models.extractors.attn_time_biased_mh import TimeAwareAttnPoolMH
from src.models.extractors.last_step import LastStepExtractor
from src.models.extractors.mean_pooling import MeanPoolingExtractor
from src.models.extractors.pma_time_biased import TimeBiasedPMA
from src.models.mamba.cls_tokens import CLSTokenMixerWrapper
from src.models.mamba.mixer_seq import MixerModelWrapper


def build_mixer_readout(encoder, adapter, args, device):
    name = getattr(args, "extractor_name", "attn_time")
    cfg = dict(getattr(args, "extractor_cfg", {}) or {})
    dim = args.d_model
    if name == "cls_token":
        backbone = CLSTokenMixerWrapper(encoder, adapter, device, **cfg)
        return backbone, MeanPoolingExtractor(), encoder.d_model

    backbone = MixerModelWrapper(encoder, adapter, device)
    bias_type = getattr(args, "time_bias_type", "linear")
    if name == "last":
        return backbone, LastStepExtractor(), dim
    if name in ("mean", "avg"):
        return backbone, MeanPoolingExtractor(), dim
    if name == "attn_time":
        pool = AttentionPoolingWithTimeExtractor(input_dim=dim + 1, hidden_dim=dim, device=device)
        return backbone, pool, dim + 1
    if name == "attn_time_biased":
        pool = TimeAwareAttnPool(d_model=dim, d_hidden=dim, bias_type=bias_type, device=device, **cfg)
        return backbone, pool, dim
    if name == "attn_time_biased_mh":
        cfg.setdefault("d_hidden", dim)
        cfg.setdefault("n_heads", getattr(args, "n_heads", 4))
        cfg.setdefault("agg", getattr(args, "agg", "concat"))
        pool = TimeAwareAttnPoolMH(d_model=dim, bias_type=bias_type, device=device, **cfg)
        return backbone, pool, pool.output_dim
    if name == "pma_time_biased":
        pool = TimeBiasedPMA(
            d_model=dim, n_heads=getattr(args, "n_heads", 4), r=getattr(args, "pma_r", 4),
            agg=getattr(args, "agg", "mean"), use_film=getattr(args, "use_film", True),
            bias_type=bias_type, alpha0=getattr(args, "alpha0", 10.0), device=device,
        )
        return backbone, pool, dim * pool.r if pool.agg == "concat" else dim
    raise ValueError(f"Unknown extractor_name: {name}")

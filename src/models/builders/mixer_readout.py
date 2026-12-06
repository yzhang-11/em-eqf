"""Pooling for event sequences and optional Mixer-specific readouts."""

from src.models.extractors.attn_pool_with_time import AttentionPoolingWithTimeExtractor
from src.models.extractors.attn_time_biased import TimeAwareAttnPool
from src.models.extractors.attn_time_biased_mh import TimeAwareAttnPoolMH
from src.models.extractors.last_step import LastStepExtractor
from src.models.extractors.mean_pooling import MeanPoolingExtractor
from src.models.extractors.pma_time_biased import TimeBiasedPMA


def build_mixer_readout(encoder, adapter, args, device):
    from src.models.mamba.mixer_seq import MixerModelWrapper

    if getattr(args, "extractor_name", None) == "cls_token":
        from src.models.mamba.cls_tokens import CLSTokenMixerWrapper

        cfg = dict(getattr(args, "extractor_cfg", {}) or {})
        backbone = CLSTokenMixerWrapper(encoder, adapter, device, **cfg)
        return backbone, MeanPoolingExtractor(), encoder.d_model

    pool, output_dim = build_sequence_pool(args, device)
    return MixerModelWrapper(encoder, adapter, device), pool, output_dim


def build_sequence_pool(args, device):
    name = getattr(args, "extractor_name", "attn_time")
    cfg = dict(getattr(args, "extractor_cfg", {}) or {})
    dim = args.d_model
    bias_type = getattr(args, "time_bias_type", "linear")
    if name == "last":
        return LastStepExtractor(), dim
    if name in ("mean", "avg"):
        return MeanPoolingExtractor(), dim
    if name == "attn_time":
        pool = AttentionPoolingWithTimeExtractor(input_dim=dim + 1, hidden_dim=dim, device=device)
        return pool, dim + 1
    if name == "attn_time_biased":
        pool = TimeAwareAttnPool(d_model=dim, d_hidden=dim, bias_type=bias_type, device=device, **cfg)
        return pool, dim
    if name == "attn_time_biased_mh":
        cfg.setdefault("d_hidden", dim)
        cfg.setdefault("n_heads", getattr(args, "n_heads", 4))
        cfg.setdefault("agg", getattr(args, "agg", "concat"))
        pool = TimeAwareAttnPoolMH(d_model=dim, bias_type=bias_type, device=device, **cfg)
        return pool, pool.output_dim
    if name == "pma_time_biased":
        pool = TimeBiasedPMA(
            d_model=dim, n_heads=getattr(args, "n_heads", 4), r=getattr(args, "pma_r", 4),
            agg=getattr(args, "agg", "mean"), use_film=getattr(args, "use_film", True),
            bias_type=bias_type, alpha0=getattr(args, "alpha0", 10.0), device=device,
        )
        return pool, dim * pool.r if pool.agg == "concat" else dim
    raise ValueError(f"Unknown extractor_name: {name}")

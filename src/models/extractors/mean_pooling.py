from .base import RepresentationExtractor


@RepresentationExtractor.register("avg")
@RepresentationExtractor.register("mean")
class MeanPoolingExtractor(RepresentationExtractor):
    """Average encoder states over the valid sequence positions."""

    def forward(self, enc_out, non_pad_mask, extra_inputs=None):
        if non_pad_mask is None:
            return enc_out.mean(dim=1)

        mask = non_pad_mask
        if mask.dim() == 2:
            mask = mask.unsqueeze(-1)
        elif mask.dim() != 3 or mask.size(-1) != 1:
            raise ValueError(
                "non_pad_mask must have shape [B, L] or [B, L, 1], "
                f"got {tuple(mask.shape)}"
            )

        if mask.shape[:2] != enc_out.shape[:2]:
            raise ValueError(
                "non_pad_mask and enc_out must have matching batch and sequence "
                f"dimensions, got {tuple(mask.shape[:2])} and "
                f"{tuple(enc_out.shape[:2])}"
            )

        weights = mask.to(device=enc_out.device, dtype=enc_out.dtype)
        summed = (enc_out * weights).sum(dim=1)
        counts = weights.sum(dim=1).clamp_min(1)
        return summed / counts

"""Conditional maximum-magnitude forecasts on the existing nonempty regression windows."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from src.data.normalization import resolve_magnitude_bounds
from src.models.task_model import TaskModel


class ExtremeWindowRegressor(TaskModel):
    def __init__(self, base_model, extractor, head, args):
        super().__init__(base_model, extractor, head)
        self.mag_min, mag_max = resolve_magnitude_bounds(args)
        self.mag_range = mag_max - self.mag_min
        self.floor = max(float(args.Mc), float(args.Mf))
        self.threshold = float(args.extreme_threshold)
        self.tail_mode = args.tail_mode
        if not math.isfinite(self.threshold) or self.threshold <= self.floor:
            raise ValueError("extreme_threshold must exceed the catalog and target cutoffs")
        if self.tail_mode not in {"regression", "gpd"}:
            raise ValueError("tail_mode must be regression or gpd")
        if getattr(args, "regression_target", "maximum") != "maximum" or getattr(args, "revin", False):
            raise ValueError("Extreme windows require direct maximum labels and no output RevIN")
        self.gpd_shape = getattr(args, "gpd_shape", "learned")
        if self.tail_mode == "gpd":
            if self.gpd_shape == "learned":
                # A shared nonnegative shape with a finite mean, initialized near 0.1.
                self.shape_logit = nn.Parameter(torch.tensor(-2.1))
            elif not 0 <= float(self.gpd_shape) < 1:
                raise ValueError("gpd_shape must be learned or a fixed value in [0, 1)")

    def forward(self, x, caches=None, *, return_components=False):
        parts = self.decode(super().forward(x, caches))
        return parts if return_components else parts["prediction"]

    def decode(self, raw_output):
        """Decode the three shared-readout channels into branch forecasts and their mixture."""
        logit, normal_raw, tail_raw = raw_output.unbind(-1)
        normal = self.floor + (self.threshold - self.floor) * normal_raw.sigmoid()
        excess = F.softplus(tail_raw) + 1e-6
        parts = {}
        if self.tail_mode == "gpd":
            shape = (0.95 * self.shape_logit.sigmoid() if self.gpd_shape == "learned"
                     else excess.new_tensor(float(self.gpd_shape)))
            parts.update(tail_scale=excess, tail_shape=shape.expand_as(excess))
            excess = excess / (1 - shape)
        tail = self.threshold + excess
        prob = logit.sigmoid()
        point = (torch.lerp(normal, tail, prob) - self.mag_min) / self.mag_range
        return dict(prediction=point, extreme_logit=logit, extreme_probability=prob,
                    ordinary_magnitude=normal, extreme_magnitude=tail, **parts)

    def exceedance_probability(self, parts, magnitude):
        """P(maximum > magnitude | history, nonempty future), for a GPD tail."""
        if self.tail_mode != "gpd" or magnitude < self.threshold:
            raise ValueError("A GPD tail and a magnitude at or above the threshold are required")
        from torch.distributions import GeneralizedPareto
        tail = GeneralizedPareto(self.threshold, parts["tail_scale"], parts["tail_shape"])
        return parts["extreme_probability"] * tail.log_survival_function(
            parts["tail_scale"].new_tensor(magnitude)
        ).exp()

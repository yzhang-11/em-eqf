"""Supervise the gate on every nonempty window and each expert on its own class."""

import torch
from torch import nn
from torch.nn import functional as F


class ExtremeWindowLoss(nn.Module):
    def __init__(self, point_loss, threshold, mag_min, mag_range):
        super().__init__()
        if point_loss.reduction != "none":
            raise ValueError("Extreme-window branch losses require criterion_cfg.reduction: none")
        self.point_loss = point_loss
        self.threshold = threshold
        self.mag_min = mag_min
        self.mag_range = mag_range

    def extreme_mask(self, normalized_target):
        return normalized_target > (self.threshold - self.mag_min) / self.mag_range

    def forward(self, parts, normalized_target):
        extreme = self.extreme_mask(normalized_target)
        target = self.mag_min + self.mag_range * normalized_target
        gate_loss = F.binary_cross_entropy_with_logits(parts["extreme_logit"], extreme.to(target.dtype))
        normal_error = self.point_loss(parts["ordinary_magnitude"], target)
        if "tail_scale" in parts:
            from torch.distributions import GeneralizedPareto
            tail = GeneralizedPareto(0., parts["tail_scale"], parts["tail_shape"])
            tail_error = -tail.log_prob((target - self.threshold).clamp_min(0))
        else:
            tail_error = self.point_loss(parts["extreme_magnitude"], target)
        # Absent classes contribute zero, including on single-class minibatches.
        normal_loss = normal_error.masked_fill(extreme, 0).sum() / (~extreme).sum().clamp_min(1)
        tail_loss = tail_error.masked_fill(~extreme, 0).sum() / extreme.sum().clamp_min(1)
        return gate_loss + normal_loss + tail_loss

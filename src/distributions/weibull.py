import math

import torch
from torch.distributions import constraints
from torch.distributions.utils import broadcast_all

from .distribution import Distribution


class Weibull(Distribution):
    arg_constraints = {"scale": constraints.positive, "shape": constraints.positive}
    support = constraints.nonnegative

    def __init__(
        self, scale: torch.Tensor, shape: torch.Tensor, eps=1e-10, validate_args=None
    ):
        self.scale, self.shape = broadcast_all(scale, shape)
        self.eps = eps
        batch_shape = self.scale.shape
        super().__init__(batch_shape, validate_args=validate_args)

    def log_hazard(self, x):
        x = torch.clamp_min(x, self.eps)
        return self.scale.log() + self.shape.log() + (self.shape - 1) * x.log()

    def log_survival(self, x):
        x = torch.clamp_min(x, self.eps)
        # Combine the rate with x**shape before exponentiating. The power alone
        # can overflow even when the cumulative hazard fits in the output dtype.
        log_h = self.scale.log() + self.shape * x.log()
        overflow = log_h >= math.log(torch.finfo(log_h.dtype).max)
        # An unrepresentable hazard gives this component zero mixture weight
        # in the backward pass. Keep exp's derivative finite on that branch.
        hazard = log_h.masked_fill(overflow, 0.0).exp()
        return -hazard.masked_fill(overflow, torch.inf)

    def log_prob(self, x):
        return self.log_hazard(x) + self.log_survival(x)

    @property
    def mean(self):
        log_lmbd = self.shape.reciprocal().neg() * self.scale.log()
        return torch.exp(log_lmbd + torch.lgamma(1 + self.shape.reciprocal()))

    def rsample(self, sample_shape=torch.Size()):
        shape = torch.Size(sample_shape) + self.batch_shape
        z = torch.empty(
            shape, device=self.scale.device, dtype=self.scale.dtype
        ).exponential_(1.0)
        samples = (z * self.scale.reciprocal() + self.eps).pow(self.shape.reciprocal())
        return samples

    def _log_cumulative_hazard(self, bound):
        return self.scale.double().log() + self.shape.double() * bound.double().clamp_min(0).log()

    def relative_log_survival(self, bound, supported):
        """Log survival relative to the best surviving supported mixture component."""
        log_h = self._log_cumulative_hazard(bound)
        valid = supported & ~torch.isnan(log_h)
        best = log_h.masked_fill(~valid, torch.inf).amin(dim=-1, keepdim=True)
        # H - H_min = H * (1 - exp(log H_min - log H)). Equal hazards
        # have zero difference, including at a zero conditioning time.
        log_fraction = (-torch.expm1(best - log_h)).log()
        return torch.where(log_h == best, 0.0, -(log_h + log_fraction).exp())

    def sample_conditional(self, lower_bound, sample_shape=torch.Size()):
        bound = torch.as_tensor(lower_bound, device=self.scale.device)
        batch_shape = torch.broadcast_shapes(bound.shape, self.batch_shape)
        noise = self.scale.new_empty(torch.Size(sample_shape) + batch_shape).exponential_()

        # H(T) = H(a) + E. Invert in log space so H(a) need not fit in a float.
        log_h_total = torch.logaddexp(self._log_cumulative_hazard(bound), noise.double().log())
        total = ((log_h_total - self.scale.double().log()) / self.shape.double()).exp()
        return torch.maximum(total, bound).to(torch.result_type(self.scale, bound))

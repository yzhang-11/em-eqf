# ref: https://zenodo.org/records/8161777 Using Deep Learning for Flexible and Scalable Earthquake Forecasting
import torch
from torch.distributions import Categorical
from torch.distributions import MixtureSameFamily as TorchMixtureSameFamily

from .distribution import Distribution
from .weibull import Weibull


class MixtureSameFamily(TorchMixtureSameFamily, Distribution):
    def __init__(
        self, mixture_distribution, component_distribution, validate_args=False
    ):
        super(MixtureSameFamily, self).__init__(
            mixture_distribution=mixture_distribution,
            component_distribution=component_distribution,
            validate_args=validate_args,
        )

    def log_hazard(self, x: torch.Tensor) -> torch.Tensor:
        return self.log_prob(x) - self.log_survival(x)

    def log_survival(self, x: torch.Tensor) -> torch.Tensor:
        x = self._pad(x)
        log_sf_x = self.component_distribution.log_survival(x)
        mix_logits = self.mixture_distribution.logits
        return torch.logsumexp(log_sf_x + mix_logits, dim=-1)  # sum over mixture components

    def sample_conditional(self, lower_bound, sample_shape=torch.Size()):
        with torch.no_grad():
            sample_len = len(sample_shape)
            batch_len = len(self.batch_shape)
            gather_dim = sample_len + batch_len
            es = self.event_shape

            # p(k | T > a) is proportional to pi_k * S_k(a). Use the original
            # categorical parameter: converting zero probabilities to logits in
            # PyTorch clamps them, and converting extreme logits to probs loses them.
            prior = self.mixture_distribution
            if prior._param is prior.logits:
                log_prior = prior.logits.double()
            else:
                log_prior = prior.probs.double().log()
            valid_prior = torch.isfinite(log_prior)
            log_prior = log_prior.masked_fill(~valid_prior, -torch.inf)
            log_prior = torch.where(valid_prior.any(dim=-1, keepdim=True), log_prior, 0.0)
            bound = torch.as_tensor(lower_bound, device=log_prior.device)
            if bound.ndim and bound.shape == self.batch_shape:
                bound = self._pad(bound)

            components = self.component_distribution
            supported = torch.isfinite(log_prior)
            if isinstance(components, Weibull):
                log_sf = components.relative_log_survival(bound, supported)
            else:
                log_sf = components.log_survival(torch.atleast_1d(bound.double()))
            logits = (log_prior + log_sf).masked_fill(
                ~supported | ~torch.isfinite(log_sf), -torch.inf
            )
            # Preserve the existing fallback for components with no defined conditional law.
            logits = torch.where(
                torch.isfinite(logits).any(dim=-1, keepdim=True), logits, log_prior
            )
            mix_sample = Categorical(logits=logits).sample(sample_shape)
            mix_shape = mix_sample.shape  # [n, B]

            # component samples [n, B, k, E] n: number of samples, B: batch size, k: number of components, E: event shape
            comp_samples = self.component_distribution.sample_conditional(
                bound, sample_shape
            )

            # Gather along the k dimension
            mix_sample_r = mix_sample.reshape(
                mix_shape + torch.Size([1] * (len(es) + 1))
            )
            mix_sample_r = mix_sample_r.repeat(
                torch.Size([1] * len(mix_shape)) + torch.Size([1]) + es
            )

            samples = torch.gather(comp_samples, gather_dim, mix_sample_r)
            return samples.squeeze(gather_dim)

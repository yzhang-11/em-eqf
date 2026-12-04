"""Four causal maximum-magnitude forecasts evaluated on one event-history batch."""
import torch
from torch import nn

from src.data.event_loader import HISTORY_ARRAY_FIELDS
from src.data.normalization import resolve_magnitude_bounds


class RegressionBaselines(nn.Module):
    names = ('training_mean', 'training_median', 'observation_window_maximum', 'persistence_maximum')

    def __init__(self, args):
        super().__init__()
        self.baseline_method = getattr(args, 'baseline_method', 'all')
        if self.baseline_method not in ('all', *self.names):
            raise ValueError(f'Unknown baseline_method {self.baseline_method!r}; choose all or one of {self.names}')
        self.mag_min, self.mag_max = resolve_magnitude_bounds(args)
        self.horizon = float(args.Tfore)
        if self.baseline_method in ('all', 'persistence_maximum') and not 0 < self.horizon <= args.Twindow:
            raise ValueError('Persistence requires a positive Tfore no longer than the available Twindow')
        self.persistence_start = 1.0 - self.horizon / args.Twindow
        self.min_forecast_mag = float(args.Mf)
        self.relative_time = HISTORY_ARRAY_FIELDS.index('t_nl')
        self.magnitude = HISTORY_ARRAY_FIELDS.index('Magnitude')
        self.register_buffer('training_mean', torch.tensor(float('nan'), dtype=torch.float64))
        self.register_buffer('training_median', self.training_mean.clone())
        self.register_buffer('training_target_end', self.training_mean.clone())

    @torch.no_grad()
    def fit(self, normalized_training_targets, latest_target_end):
        y = torch.as_tensor(normalized_training_targets, device=self.training_mean.device, dtype=torch.float64)
        if y.ndim != 1 or not y.numel() or not torch.isfinite(y).all():
            raise ValueError('Expected finite, nonempty regression training targets')
        self.training_target_end.fill_(float(latest_target_end))
        self.training_mean.copy_(y.mean())
        self.training_median.copy_(torch.quantile(y, 0.5))

    def forward(self, history):
        """Return normalized predictions, [B, 4] in all mode or [B] for one method."""
        batch = history.shape[0]
        mean = self.training_mean.expand(batch)
        median = self.training_median.expand(batch)
        if self.baseline_method == 'training_mean':
            return mean
        if self.baseline_method == 'training_median':
            return median

        obs_peak = recent_peak = median
        if history.shape[1]:
            mag = history[:, :, self.magnitude]
            t = history[:, :, self.relative_time]
            # Histories already exclude the origin. A row of all zeros is padding.
            observed = history.ne(0).any(dim=-1)
            recent = observed & (t >= self.persistence_start) & (mag >= self.min_forecast_mag)
            normalized = (mag - self.mag_min) / (self.mag_max - self.mag_min)

            def maximum(mask):
                peak = normalized.masked_fill(~mask, -torch.inf).amax(dim=1)
                return torch.where(mask.any(dim=1), peak, median)

            obs_peak = maximum(observed)
            recent_peak = maximum(recent)
        if self.baseline_method == 'all':
            return torch.stack((mean, median, obs_peak, recent_peak), dim=1)
        return obs_peak if self.baseline_method == 'observation_window_maximum' else recent_peak

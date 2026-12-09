"""Causal Gutenberg–Richter magnitude baselines on the TPP batches."""

import math

import torch

from src.distributions import GutenbergRichter
from src.models.tpp.tpp_model import TPPModel
from src.models.updaters.bayesian_b_updater import BayesianGRBUpdater


class MagnitudeBaselines(TPPModel):
    names = ("sliding_window", "bayesian")

    def __init__(self, args):
        super().__init__()
        method = getattr(args, "baseline_method", "all")
        if method not in ("all", *self.names):
            raise ValueError(f"Unknown magnitude baseline: {method}")
        self.methods = self.names if method == "all" else (method,)
        self.mc = float(args.mag_completeness)
        self.mag_max = float(getattr(args, "mag_max", 10.0))
        self.window = float(getattr(args, "b_window_len", 30.0))
        self.min_count = int(getattr(args, "b_min_count", 50))
        self.prior_b = float(getattr(args, "b_prior", 1.0))
        self.reduction = getattr(args, "loss_reduction", "per_time")
        if self.window <= 0 or self.min_count < 1 or self.prior_b <= 0 or self.mag_max <= self.mc:
            raise ValueError("Expected positive window, minimum count and prior b, and mag_max > Mc")
        self.bayesian = BayesianGRBUpdater(
            Mc=self.mc,
            delta=float(getattr(args, "b_delta", 0.98)),
            a0=float(getattr(args, "b_a0", 50.0)),
            init_b_target=self.prior_b,
            write_back=False,
            dtype=torch.float64,
        )

    def _window_b(self, mags, times):
        # Prefix sums over [t_i - window, t_i], stopping before event i.
        excess = mags - self.mc
        valid = excess >= 0
        counts = torch.cat((mags.new_zeros(1), valid.cumsum(0)))
        sums = torch.cat((mags.new_zeros(1), excess.clamp_min(0).cumsum(0)))
        left = torch.searchsorted(times, times - self.window)
        count = counts[:-1] - counts[left]
        total = sums[:-1] - sums[left]
        return torch.where(
            (count >= self.min_count) & (total > 0),
            count / (math.log(10.0) * total.clamp_min(torch.finfo(mags.dtype).tiny)),
            self.prior_b,
        )

    @torch.no_grad()
    def predict_b(self, batch):
        """Return each method's pre-event b values in padded batch alignment."""
        predictions = {name: torch.full_like(batch.mag, self.prior_b) for name in self.methods}
        # The existing Bayesian updater iterates over events. Run it on CPU.
        mags_cpu = batch.mag.to(device="cpu", dtype=torch.float64)
        if "sliding_window" in predictions:
            # Build relative times in float64 before taking 30-day differences.
            times_cpu = batch.inter_times.to(device="cpu", dtype=torch.float64).cumsum(dim=-1)
        for row, size in enumerate(batch.end_idx.tolist()):
            if size == 0:
                continue
            mags = mags_cpu[row, :size]
            if "sliding_window" in predictions:
                predictions["sliding_window"][row, :size] = self._window_b(mags, times_cpu[row, :size])
            if "bayesian" in predictions and size > 1:
                posterior = self.bayesian.fit({"mag": mags[:-1]})["b_mean"]
                predictions["bayesian"][row, 1:size] = posterior
        return predictions

    def nll_loss(self, batch, *, reduction=None):
        mask = batch.nll_event_mask.bool()
        in_support = (batch.mag >= self.mc) & (batch.mag <= self.mag_max)
        if (mask & ~in_support).any():
            raise ValueError("Scored magnitudes must be within [mag_completeness, mag_max]")
        nll = {}
        for name, b in self.predict_b(batch).items():
            dist = GutenbergRichter(b, mag_min=self.mc, mag_max=self.mag_max)
            nll[f"{name}_mag"] = -dist.log_likelihood(batch.mag, mask)
        return self.reduce_nll_dict(nll, batch, reduction=self.reduction if reduction is None else reduction)

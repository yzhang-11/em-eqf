"""Causal Gutenberg–Richter magnitude baselines on the TPP batches."""

import math
from copy import deepcopy

import torch

from src.distributions import GutenbergRichter
from src.models.tpp.tpp_model import TPPModel
from src.models.updaters.bayesian_b_updater import BayesianGRBUpdater


class MagnitudeBaselines(TPPModel):
    names = ("sliding_window", "bayesian", "training_constant")

    def __init__(self, args):
        super().__init__()
        method = getattr(args, "baseline_method", "all")
        if method not in ("all", *self.names):
            raise ValueError(f"Unknown magnitude baseline: {method}")
        self.methods = self.names if method == "all" else (method,)
        self.mc = float(args.mag_completeness)
        self.mag_max = float(getattr(args, "mag_max", 10.0))
        # Configs written before event-count windows used days.
        self.window_mode = getattr(args, "b_window_mode", "time")
        self.window_count = int(getattr(args, "b_window_count", 200))
        self.window = float(getattr(args, "b_window_len", 30.0))
        self.min_count = int(getattr(args, "b_min_count", 50))
        self.prior_b = float(getattr(args, "b_prior", 1.0))
        self.reduction = getattr(args, "loss_reduction", "per_time")
        self.training_b = None
        if self.window_mode not in ("time", "event_count"):
            raise ValueError("b_window_mode must be 'time' or 'event_count'")
        if self.window_mode == "event_count" and self.window_count < self.min_count:
            raise ValueError("b_window_count must be at least b_min_count")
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

    @torch.no_grad()
    def fit(self, train_loader):
        """Fit the constant b using only events scored in the training split."""
        if "training_constant" not in self.methods:
            return
        count = 0
        total = 0.0
        for batch in train_loader:
            mags = batch.mag[batch.nll_event_mask.bool()].double()
            self._validate_scored_magnitudes(mags)
            count += mags.numel()
            total += (mags - self.mc).sum().item()
        if total <= 0:
            raise ValueError("Fitting training_constant requires training magnitudes above Mc")
        self.training_b = count / (math.log(10.0) * total)

    def _validate_scored_magnitudes(self, mags):
        if not ((mags >= self.mc) & (mags <= self.mag_max)).all():
            raise ValueError("Scored magnitudes must be within [mag_completeness, mag_max]")

    def window_statistics(self, mags, times):
        """Prior count and excess sum at each event, excluding the target even at ties."""
        excess = mags - self.mc
        valid = excess >= 0
        counts = torch.nn.functional.pad(valid.long().cumsum(0), (1, 0))
        sums = torch.nn.functional.pad(excess[valid].cumsum(0), (1, 0))
        right = counts[:-1]
        if self.window_mode == "event_count":
            left = (right - self.window_count).clamp_min(0)
        else:
            left = counts[torch.searchsorted(times, times - self.window)]
        return right - left, sums[right] - sums[left]

    def _window_b(self, mags, times):
        count, total = self.window_statistics(mags, times)
        return torch.where(
            (count >= self.min_count) & (total > 0),
            count.to(total.dtype) / (math.log(10.0) * total.clamp_min(torch.finfo(mags.dtype).tiny)),
            self.prior_b,
        )

    @torch.no_grad()
    def predict_b(self, batch):
        """Return each method's pre-event b values in padded batch alignment."""
        predictions = {}
        if "training_constant" in self.methods:
            if self.training_b is None:
                raise RuntimeError("Fit training_constant on the training loader before scoring")
            predictions["training_constant"] = torch.full_like(batch.mag, self.training_b)
        for name in self.methods:
            if name != "training_constant":
                predictions[name] = torch.full_like(batch.mag, self.prior_b)
        if len(self.methods) == 1 and "training_constant" in predictions:
            return predictions
        # The existing Bayesian updater iterates over events. Run it on CPU.
        mags_cpu = batch.mag.to(device="cpu", dtype=torch.float64)
        if "sliding_window" in predictions:
            # Build relative times in float64 before taking window differences.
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

    def nll_loss(self, batch, *, reduction=None, report_both=False):
        mask = batch.nll_event_mask.bool()
        self._validate_scored_magnitudes(batch.mag[mask])
        nll = {}
        for name, b in self.predict_b(batch).items():
            dist = GutenbergRichter(b, mag_min=self.mc, mag_max=self.mag_max)
            nll[f"{name}_mag"] = -dist.log_likelihood(batch.mag, mask)
        reduction = self.reduction if reduction is None else reduction
        out = self.reduce_nll_dict(nll, batch, reduction=reduction)
        if report_both:
            for unit in ("per_event", "per_time"):
                reduced = self.reduce_nll_dict(nll, batch, reduction=unit)
                out.update({f"{key}_{unit}": value for key, value in reduced.items()})
        return out


@torch.no_grad()
def select_magnitude_parameters(args, val_loader):
    """Select each baseline independently by pooled validation NLL/event, then freeze args."""
    if not getattr(args, "b_select_on_validation", False):
        return {}
    model = MagnitudeBaselines(args)
    window_key = "b_window_count" if model.window_mode == "event_count" else "b_window_len"
    scores = {}
    for method, key in (("sliding_window", window_key), ("bayesian", "b_delta")):
        if method not in model.methods:
            continue
        candidates = getattr(args, f"{key}_grid", None)
        if not candidates or val_loader is None:
            raise ValueError(f"Validation selection requires {key}_grid and a validation split")
        trial = deepcopy(args)
        trial.baseline_method = method
        scores[key] = {}
        for value in candidates:
            setattr(trial, key, value)
            candidate = MagnitudeBaselines(trial)
            total, count = 0.0, 0
            for batch in val_loader:
                count += int(batch.nll_event_mask.sum())
                total += candidate.nll_loss(batch, reduction="sum")[f"{method}_mag"].item()
            if count == 0 or not math.isfinite(total):
                raise ValueError(f"Expected finite validation NLL and scored events for {key}={value}")
            scores[key][value] = total / count
    for key, grid in scores.items():
        setattr(args, key, min(grid, key=grid.get))
    return scores

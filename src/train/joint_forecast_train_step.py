"""Masked classification and maximum-magnitude regression on separate histories."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from torch.nn import functional as F
from torch.utils.data import DataLoader, SequentialSampler

from src.data.normalization import inverse_normalize_magnitude_range
from src.utils.metrics import plot_regression_scatter, plot_regression_series, regression_metrics
from .multiwindow_train_step import (
    _collect_predictions, _save_distribution, resolve_task_thresholds, score_classification, train_masked,
)


class JointForecastLoss(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        self.n_clf = len(args.forecast_tasks) if args.task_mode != "regression" else 0
        self.has_regression = args.task_mode != "classification"
        self.beta = float(args.regression_beta)
        weight = float(args.regression_weight)
        if not np.isfinite(self.beta) or self.beta < 0 or not np.isfinite(weight) or weight <= 0:
            raise ValueError("Expected finite regression_beta >= 0 and regression_weight > 0")
        self.weights = [1.0 / self.n_clf] * self.n_clf if self.n_clf else []
        if self.has_regression:
            self.weights.append(weight if self.n_clf else 1.0)

    def forward(self, prediction, target):
        losses = []
        if self.n_clf:
            losses.append(F.binary_cross_entropy_with_logits(prediction[:, :self.n_clf], target[:, :self.n_clf],
                                                             reduction="none"))
        if self.has_regression:
            losses.append(F.smooth_l1_loss(prediction[:, -1:], target[:, -1:], reduction="none", beta=self.beta))
        return torch.cat(losses, dim=1)


def _predict(model, batch, targets, device):
    # Missing branch inputs never enter the encoder. Scatter only observed
    # predictions back to the common origin axis for loss masking and reporting.
    outputs = model(**{key: history.to(device) for key, (_, history) in batch.items()})
    prediction = targets.new_zeros(targets.shape, device=device)
    for key, values in outputs.items():
        rows = batch[key][0].to(device)
        columns = slice(-1, None) if key == "regression" else slice(0, values.shape[1])
        prediction[rows, columns] = values
    return prediction


def train(data_loader, model, criterion, optimizer, scheduler, device, accumulation_steps=1,
          ema_model=None, max_grad_norm=3.0):
    names = [f"{name}/bce" for name in data_loader.dataset.task_names]
    if criterion.has_regression:
        names.append("regression/smooth_l1")
    return train_masked(data_loader, model, criterion, optimizer, scheduler, device, accumulation_steps,
                        ema_model, max_grad_norm, _predict, criterion.weights, names)


def _magnitudes(dataset, predictions):
    predicted, target, mask = predictions
    low, high = dataset.mag_bounds
    def decode(values):
        return inverse_normalize_magnitude_range(values[:, -1].numpy(), mag_min=low, mag_max=high)
    return decode(target), decode(predicted), mask[:, -1].numpy()


def _ordered_predictions(loader, model, device):
    if not isinstance(loader.sampler, SequentialSampler):
        loader = DataLoader(loader.dataset, batch_size=loader.batch_size, collate_fn=loader.collate_fn)
    return _collect_predictions(loader, model, device, predict=_predict)


def _evaluate(data_loader, model, criterion, device, threshold=None, output_path=None, train_loader=None, val_loader=None,
              *, testing=False):
    dataset = data_loader.dataset
    names = dataset.task_names
    predictions = _ordered_predictions(data_loader, model, device)
    pred, target, valid = predictions
    per_task = criterion(pred, target).masked_fill(~valid, 0).sum(0) / valid.sum(0)
    loss = float(np.dot(per_task.numpy(), criterion.weights))
    folder = output_path.parent / output_path.stem.removeprefix("predictions_") if output_path else None
    metrics = score_classification(names, pred, target, valid, per_task, threshold, folder)
    arrays = {"origin_day": dataset.forecast_origins}
    if output_path and names:
        k = len(names)
        mask = valid[:, :k].numpy()
        logits = np.where(mask, pred[:, :k].numpy(), np.nan)
        arrays.update(task_names=np.array(names), valid_mask=mask, logits=logits, score=expit(logits),
                      target=target[:, :k].numpy(), threshold=np.array([threshold[name] for name in names]))
    series = {}
    if criterion.has_regression:
        y, forecast, mask = _magnitudes(dataset, predictions)
        series["Test"] = (y[mask], forecast[mask])
        scores = regression_metrics(*series["Test"], include_rank=testing, include_dtw=testing)
        scores.update(n=int(mask.sum()), smooth_l1=float(per_task[-1]))
        # Omit undefined correlations from validation logging and use null in the test report.
        metrics.update({f"regression/{k}": v for k, v in scores.items() if np.isfinite(v)})
        if folder:
            reg_dir = folder / "regression"
            reg_dir.mkdir(parents=True, exist_ok=True)
            report = {k: v if np.isfinite(v) else None for k, v in scores.items()}
            (reg_dir / "metrics_test.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            arrays.update(regression_valid_mask=mask, regression_target=np.where(mask, y, np.nan),
                          regression_prediction=np.where(mask, forecast, np.nan))
    if output_path:
        np.savez_compressed(output_path, **arrays)
        for split, loader in (("train", train_loader), ("val", val_loader)):
            if loader is None:
                continue
            result = _ordered_predictions(loader, model, device)
            p, t, v = result
            for col, name in enumerate(names):
                mask = v[:, col]
                _save_distribution(folder / name, split, expit(p[mask, col].numpy()), t[mask, col].numpy())
            if criterion.has_regression:
                y, forecast, mask = _magnitudes(loader.dataset, result)
                series["Train" if split == "train" else "Validation"] = (y[mask], forecast[mask])
        if criterion.has_regression:
            ordered = {s: series[s] for s in ("Train", "Validation", "Test") if s in series}
            plot_regression_scatter(ordered, reg_dir / "regression_scatter.png", show=False)
            plot_regression_series(ordered, reg_dir / "regression_series.png", show=False)
    metrics["loss"] = loss
    return loss, metrics


def validate(data_loader, model, criterion, device):
    return _evaluate(data_loader, model, criterion, device)


def test(data_loader, model, criterion, device, threshold=None, save_dir=None, prediction_filename="predictions_test.npz",
         train_loader=None, val_loader=None):
    if data_loader.dataset.task_names:
        threshold = resolve_task_thresholds(data_loader.dataset.task_names, threshold)
    output_path = Path(save_dir) / prediction_filename if save_dir is not None else None
    return _evaluate(data_loader, model, criterion, device, threshold, output_path, train_loader, val_loader,
                     testing=True)

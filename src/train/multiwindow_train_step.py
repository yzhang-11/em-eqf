"""Training and scoring a shared encoder on masked binary forecast tasks."""

import json
import logging
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import precision_recall_fscore_support

from src.utils.metrics import (
    classification_metrics, plot_and_save_confusion_matrix, plot_and_save_pr_curve,
    plot_and_save_roc_curve, plot_classification_distribution,
)
from .trainer import step_scheduler

logger = logging.getLogger(__name__)


def _logits(model, x, targets, device):
    logits = model(x.to(device))
    # TaskModel squeezes the head dimension for a one-task configuration.
    if logits.ndim == 1:
        logits = logits.unsqueeze(-1)
    if logits.shape != targets.shape:
        raise ValueError(f"Logits {logits.shape} do not match targets {targets.shape}")
    return logits


def train(data_loader, model, criterion, optimizer, scheduler, device, accumulation_steps=1,
          ema_model=None, max_grad_norm=3.0):
    names = data_loader.dataset.task_names
    return train_masked(data_loader, model, criterion, optimizer, scheduler, device, accumulation_steps,
                        ema_model, max_grad_norm, _logits, [1 / len(names)] * len(names),
                        [f"{name}/bce" for name in names])


def train_masked(data_loader, model, criterion, optimizer, scheduler, device, accumulation_steps,
                 ema_model, max_grad_norm, predict, task_weights, metric_names):
    model.train()
    dataset = data_loader.dataset
    counts = torch.as_tensor(dataset.valid_mask.sum(axis=0), device=device)
    # Normalize by each task's observed origins before applying its configured weight.
    weights = len(dataset) * torch.as_tensor(task_weights, device=device) / counts
    sums = torch.zeros_like(weights)
    optimizer.zero_grad()
    for batch, (x, y, valid) in enumerate(data_loader):
        y, valid = y.to(device), valid.to(device)
        losses = criterion(predict(model, x, y, device), y).masked_fill(~valid, 0).sum(dim=0)
        sums += losses.detach()
        group_start = (batch // accumulation_steps) * accumulation_steps * data_loader.batch_size
        group_size = min(accumulation_steps * data_loader.batch_size, len(dataset) - group_start)
        ((losses * weights).sum() / group_size).backward()
        if (batch + 1) % accumulation_steps == 0 or batch + 1 == len(data_loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
            if scheduler is not None:
                step_scheduler(scheduler, event="step")
            if ema_model is not None:
                ema_model.update_parameters(model)
    per_task = (sums / counts).tolist()
    return float(np.dot(per_task, task_weights)), dict(zip(metric_names, per_task))


def _task_metrics(labels, logits, threshold):
    scores = expit(logits)
    positives = int(labels.sum())
    metrics = dict(n=len(labels), positives=positives, brier=float(np.mean((scores - labels) ** 2)))
    if 0 < positives < len(labels):
        values = classification_metrics(labels, logits, threshold=threshold)
        for key in ("auc", "pr_auc", "precision", "recall", "f1", "fpr", "tpr", "R", "conf"):
            metrics[key] = float(values[key])
        threshold = min(1.0, values["threshold"])
    else:
        # A validation split with a single class has no ROC operating point.
        if threshold is None:
            threshold = 0.0 if positives else 1.0
        decisions = scores > threshold
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, decisions, average="binary", zero_division=0,
        )
        metrics.update(precision=float(precision), recall=float(recall), f1=float(f1))
        if positives:
            metrics["pr_auc"] = 1.0
        else:
            metrics["fpr"] = float(decisions.mean())
    metrics["threshold"] = float(threshold)
    return metrics


@torch.no_grad()
def _collect_predictions(data_loader, model, device, predict=_logits):
    model.eval()
    logits, targets, masks = [], [], []
    for x, y, valid in data_loader:
        logits.append(predict(model, x, y, device).cpu())
        targets.append(y)
        masks.append(valid)
    return torch.cat(logits), torch.cat(targets), torch.cat(masks)


def _save_distribution(folder, split, scores, labels):
    split_title = {"train": "Train", "val": "Validation", "test": "Test"}[split]
    plot_classification_distribution(
        scores, labels, title=f"{split_title} Set Prediction Distribution ({folder.name}, n={len(labels)})",
        save_path=folder / f"{split}_pred_distribution.png", show=False,
    )


def _save_window_test(folder, labels, logits, metrics):
    folder.mkdir(parents=True, exist_ok=True)
    scores = expit(logits)
    plot_and_save_roc_curve(labels, scores, metrics.get("auc"), folder, show=False)
    plot_and_save_pr_curve(labels, scores, metrics.get("pr_auc"), folder, show=False)
    plot_and_save_confusion_matrix(labels, scores, threshold=metrics["threshold"], save_dir=folder,
                                   apply_sigmoid=False, show=False)
    _save_distribution(folder, "test", scores, labels)
    (folder / "metrics_test.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n",
                                              encoding="utf-8")


def _evaluate(data_loader, model, criterion, device, thresholds=None, prediction_path=None, report_dir=None):
    logits, targets, masks = _collect_predictions(data_loader, model, device)
    per_task_bce = criterion(logits, targets).masked_fill(~masks, 0).sum(0) / masks.sum(0)
    names = data_loader.dataset.task_names
    metrics = score_classification(names, logits, targets, masks, per_task_bce, thresholds, report_dir)
    if prediction_path is not None:
        np.savez_compressed(
            prediction_path, origin_day=data_loader.dataset.forecast_origins,
            task_names=np.array(names), target=targets.numpy(), valid_mask=masks.numpy(),
            logits=logits.numpy(), score=expit(logits.numpy()),
            threshold=np.array([metrics[f"{name}/threshold"] for name in names]),
        )
    logger.info("Multi-window macro BCE %.5f, Brier %.5f", metrics["bce"], metrics["brier"])
    return metrics["bce"], metrics


def score_classification(names, logits, targets, masks, per_task_bce, thresholds=None, report_dir=None):
    metrics = {}
    for col, name in enumerate(names):
        valid = masks[:, col]
        task_labels = targets[valid, col].numpy()
        task_logits = logits[valid, col].numpy()
        values = _task_metrics(task_labels, task_logits, None if thresholds is None else thresholds[name])
        values["bce"] = float(per_task_bce[col])
        if report_dir is not None:
            _save_window_test(report_dir / name, task_labels, task_logits, values)
        metrics.update({f"{name}/{key}": value for key, value in values.items()})
    for key in ("auc", "pr_auc", "f1", "brier", "bce"):
        defined = [metrics[f"{name}/{key}"] for name in names if f"{name}/{key}" in metrics]
        if defined:
            metrics[key] = float(np.mean(defined))
    return metrics


def validate(data_loader, model, criterion, device):
    return _evaluate(data_loader, model, criterion, device)


def resolve_task_thresholds(names, threshold):
    if isinstance(threshold, (int, float)):
        threshold = dict.fromkeys(names, threshold)
    if not isinstance(threshold, dict) or set(threshold) != set(names):
        raise ValueError("Testing requires a saved validation threshold for every forecast task")
    if not all(np.isfinite(v) and 0 <= v <= 1 for v in threshold.values()):
        raise ValueError("Forecast thresholds must be finite probabilities")
    return threshold


def test(data_loader, model, criterion, device, threshold, save_dir=None, prediction_filename="predictions_test.npz",
         train_loader=None, val_loader=None):
    names = data_loader.dataset.task_names
    threshold = resolve_task_thresholds(names, threshold)
    if save_dir is None:
        return _evaluate(data_loader, model, criterion, device, threshold)
    prediction_path = Path(save_dir) / prediction_filename
    report_dir = prediction_path.parent / prediction_path.stem.removeprefix("predictions_")
    result = _evaluate(data_loader, model, criterion, device, threshold, prediction_path, report_dir)
    for split, loader in (("train", train_loader), ("val", val_loader)):
        if loader is None:
            continue
        logits, targets, masks = _collect_predictions(loader, model, device)
        for col, name in enumerate(loader.dataset.task_names):
            valid = masks[:, col]
            _save_distribution(report_dir / name, split, expit(logits[valid, col].numpy()), targets[valid, col].numpy())
    logger.info("Saved per-window test reports to %s", report_dir)
    return result

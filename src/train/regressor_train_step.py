import torch
import os
import numpy as np
from tqdm import tqdm
from src.utils.metrics import regression_metrics, log_metrics, plot_regression_scatter, plot_regression_series
from src.data.preparation_modules.common import _resolve_subset_base_indices
from src.data.sampling import EpochShuffleSampler
from src.models.regression_baselines import RegressionBaselines
from .extreme_window_loss import ExtremeWindowLoss
from .trainer import step_scheduler

def _score_predictions(model, targets, predictions, **options):
    if getattr(model, 'baseline_method', None) == 'all':
        return {f'{name}/{key}': value
                for name, column in zip(model.names, predictions.T)
                for key, value in regression_metrics(targets, column, **options).items()}
    return regression_metrics(targets, predictions, **options)


def _loss_target(model, y, pred, dataset):
    if getattr(dataset, "residual_stats", None) is not None:
        return y[:, 0]
    if getattr(model, 'baseline_method', None) == 'all':
        return y[:, None].expand_as(pred)
    return y


def _predict_and_loss(model, criterion, x, y, dataset, component_batches=None):
    if isinstance(criterion, ExtremeWindowLoss):
        parts = model(x, return_components=True)
        if component_batches is not None:
            component_batches.append({key: value.detach().cpu() for key, value in parts.items()})
        return parts["prediction"], criterion(parts, y)
    pred = model(x)
    return pred, criterion(pred, _loss_target(model, y, pred, dataset))


def _metric_values(dataset, targets, predictions, *, physical=False):
    if getattr(dataset, "residual_stats", None) is not None:
        z, persistence = targets.T
        return (dataset.inverse_normalize_label(z, persistence),
                dataset.inverse_normalize_label(predictions, persistence))
    if physical and hasattr(dataset, "inverse_normalize_label"):
        return dataset.inverse_normalize_label(targets), dataset.inverse_normalize_label(predictions)
    return targets, predictions


def _restore_window_order(loader, targets, predictions):
    sampler = getattr(loader, "sampler", None)
    if isinstance(sampler, EpochShuffleSampler):
        # EpochShuffleSampler replays the exact permutation used by this pass.
        order = np.argsort(list(sampler))
        return targets[order], predictions[order]
    return targets, predictions


def train(
    data_loader,
    model,
    criterion,
    optimizer,
    scheduler,
    device,
    accumulation_steps=2,
    ema_model=None,
    max_grad_norm=3.0,
):
    dataset = get_root_dataset(data_loader)
    if isinstance(model, RegressionBaselines):
        indices = _resolve_subset_base_indices(data_loader.dataset)
        last_target_end = dataset.forecast_origins[indices].max() + model.horizon
        model.fit(np.asarray(dataset.labels)[indices], last_target_end)
        return validate(data_loader, model, criterion, device)

    model.train()
    total_loss = 0
    all_node_preds = []  
    all_node_targets = []  
    optimizer.zero_grad()
    for batch, (x, y) in enumerate(tqdm(data_loader, desc="Training")):
        x, y = x.to(device), y.to(device)

        # Magnitude noise augmentation on training inputs (only non-pad positions)
        noise_std = float(getattr(model, "mag_noise_std", 0.0) or 0.0)
        if noise_std > 0.0:
            noise_type = getattr(model, "mag_noise_type", "gaussian")
            # Non-pad mask inferred from arrival time channel (channel 0)
            non_pad_mask = (x[:, :, 0] != 0).to(x.dtype)
            if noise_type == "uniform":
                noise = (torch.rand_like(x[:, :, 2]) - 0.5) * 2.0 * noise_std
            else:
                noise = torch.randn_like(x[:, :, 2]) * noise_std
            # Apply noise only to magnitude channel (channel index 2)
            x[:, :, 2] = x[:, :, 2] + noise * non_pad_mask
        
        pred, loss = _predict_and_loss(model, criterion, x, y, dataset)
        loss = loss/accumulation_steps  
        loss.backward()
        
        if (batch + 1) % accumulation_steps == 0 or (batch + 1) == len(data_loader): 
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            optimizer.step()  
            optimizer.zero_grad()
            step_scheduler(scheduler, event='step')
            if ema_model is not None:
                ema_model.update_parameters(model)

        total_loss += loss.item()*accumulation_steps

        all_node_preds.append(pred.cpu().detach().numpy())
        all_node_targets.append(y.cpu().detach().numpy())

        if batch % 100 == 0:
            tqdm.write(f"Batch {batch:>5d}/{len(data_loader):>5d} | Loss: {loss.item():.6f}")

  
    all_node_preds = np.concatenate(all_node_preds, axis=0)
    all_node_targets = np.concatenate(all_node_targets, axis=0)
    all_node_targets, all_node_preds = _restore_window_order(data_loader, all_node_targets, all_node_preds)
    metrics = regression_metrics(*_metric_values(dataset, all_node_targets, all_node_preds),
                                 include_dtw=False, include_rank=False)
    log_metrics(metrics, prefix="Training")
    avg_train_loss = total_loss / len(data_loader)
    
    return avg_train_loss, metrics

@torch.no_grad()
def _evaluate_loader(data_loader, model, criterion, device, description):
    dataset = get_root_dataset(data_loader)
    model.eval()
    predictions, targets, component_batches = [], [], []
    total_loss = 0.
    for x, y in tqdm(data_loader, desc=description):
        pred, loss = _predict_and_loss(model, criterion, x.to(device), y.to(device), dataset, component_batches)
        predictions.append(pred.cpu())
        targets.append(y.cpu())
        total_loss += loss.item()

    targets = torch.cat(targets)
    parts = {}
    if component_batches:
        # Average each expert over its class in the full split, independent of batch size.
        parts = {key: torch.cat([batch[key] for batch in component_batches]) for key in component_batches[0]}
        avg_loss = criterion(parts, targets).item()
    else:
        avg_loss = total_loss / len(data_loader)
    return targets.numpy(), torch.cat(predictions).numpy(), avg_loss, parts


def validate(data_loader, model, criterion, device):
    targets, predictions, avg_loss, _ = _evaluate_loader(data_loader, model, criterion, device, "Validating")
    values = _metric_values(get_root_dataset(data_loader), targets, predictions)
    metrics = _score_predictions(model, *values, include_dtw=False, include_rank=False)
    log_metrics(metrics, prefix="Validation")
    return avg_loss, metrics


def test(data_loader, model, criterion, device, save_dir=None):
    dataset = get_root_dataset(data_loader)
    all_node_targets, all_node_preds, avg_test_loss, parts = _evaluate_loader(
        data_loader, model, criterion, device, "Testing",
    )
    physical_targets, physical_predictions = _metric_values(dataset, all_node_targets, all_node_preds, physical=True)
    def test_scores(targets, predictions):
        scores = _score_predictions(model, targets, predictions)
        if isinstance(model, RegressionBaselines):
            # Undefined correlations of constant forecasts are null in the JSON report.
            return {k: v if np.isfinite(v) else None for k, v in scores.items()}
        return scores

    metrics = test_scores(physical_targets, physical_predictions)
    output = dict(target=physical_targets, prediction=physical_predictions)
    if getattr(dataset, "residual_stats", None) is not None:
        output.update(persistence_maximum=all_node_targets[:, 1], standardized_prediction=all_node_preds)
    if isinstance(model, RegressionBaselines):
        indices = _resolve_subset_base_indices(data_loader.dataset)
        origins = dataset.forecast_origins[indices]
        if np.any(np.diff(origins) <= 0) or model.training_target_end.item() > origins[0]:
            raise ValueError("Baseline evaluation requires chronological test origins after completed training targets")
        names = model.names if model.baseline_method == 'all' else [model.baseline_method]
        keep = []
        next_origin = -np.inf
        for i, origin in enumerate(origins):
            if origin >= next_origin:
                keep.append(i)
                next_origin = origin + model.horizon
        output.update(origin_day=origins, baseline_names=np.asarray(names), nonoverlap_indices=keep)
        metrics['n'] = len(origins)
        metrics['nonoverlap'] = {
            'n': len(keep), **test_scores(physical_targets[keep], physical_predictions[keep]),
        }
    if parts:
        from src.utils.extreme_window_metrics import score_extreme_windows

        extreme = criterion.extreme_mask(torch.as_tensor(all_node_targets)).numpy()
        output.update({key: value.numpy() for key, value in parts.items()
                       if key not in {"prediction", "extreme_logit"}})
        output.update(is_extreme=extreme, extreme_threshold=criterion.threshold)
        metrics.update(score_extreme_windows(output))
    if save_dir:
        np.savez_compressed(os.path.join(save_dir, 'predictions_test.npz'), **output)
    log_metrics(metrics, prefix="Test")

    return avg_test_loss, metrics


def get_root_dataset(loader):
        dataset = loader.dataset
        while isinstance(dataset, torch.utils.data.Subset):
            dataset = dataset.dataset
        return dataset

@torch.no_grad()
def collect_predictions(loader,model,device):
    y_true, y_pred = [], []
    dataset = get_root_dataset(loader)

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            preds = model(x).cpu().numpy()
            labels = y.cpu().numpy()

            labels, preds = _metric_values(dataset, labels, preds, physical=True)

            y_true.extend(labels)
            y_pred.extend(preds)

    return _restore_window_order(loader, np.array(y_true), np.array(y_pred))


def get_data_dict(loaders, model, device):
        split_names = ["Train", "Validation", "Test"]
        data_dict = {}
        for name, loader in zip(split_names, loaders):
            true, pred = collect_predictions(loader, model, device)
            data_dict[name] = (true, pred)
        return data_dict


def evaluate_persistence_blend(model, train_loader, val_loader, test_loader, device, save_dir, horizon, lookback, weight):
    model.eval()
    dataset = get_root_dataset(test_loader)
    past = dataset.persistence_maxima(horizon, lookback)
    series = {}
    for split, loader in (("Train", train_loader), ("Validation", val_loader), ("Test", test_loader)):
        if not isinstance(loader.sampler, torch.utils.data.SequentialSampler) or get_root_dataset(loader) is not dataset:
            raise ValueError("Blended predictions require sequential loaders from the same event dataset")
        indices = _resolve_subset_base_indices(loader.dataset)
        targets, direct = collect_predictions(loader, model, device)
        peak = past[indices]
        blended = np.where(np.isnan(peak), direct, (1 - weight) * direct + weight * peak)
        series[split] = targets, blended
        if split == "Test":
            np.savez_compressed(os.path.join(save_dir, "predictions_test.npz"), origin_day=dataset.forecast_origins[indices],
                                target=targets, prediction=blended, direct_prediction=direct,
                                persistence_maximum=peak, persistence_weight=weight)
    plot_regression_scatter(series, save_path=os.path.join(save_dir, "regression_scatter.png"))
    plot_regression_series(series, save_path=os.path.join(save_dir, "regression_series.png"))
    metrics = regression_metrics(*series["Test"])
    return {k: value if np.isfinite(value) else None for k, value in metrics.items()}

def visualize_results(model, train_loader, val_loader, test_loader, device, save_dir):
    """
    Visualize regression model predictions across train, validation, and test sets.
    Applies inverse normalization if dataset provides it.
    """
    model.eval()
    os.makedirs(save_dir, exist_ok=True)
    data_dict = get_data_dict([train_loader, val_loader, test_loader], model, device)

    def plot_split_predictions(series, suffix=""):
        plot_regression_scatter(series, save_path=os.path.join(save_dir, f"regression_scatter{suffix}.png"))
        plot_regression_series(series, save_path=os.path.join(save_dir, f"regression_series{suffix}.png"))

    if getattr(model, 'baseline_method', None) == 'all':
        for i, name in enumerate(model.names):
            series = {split: (target, prediction[:, i]) for split, (target, prediction) in data_dict.items()}
            plot_split_predictions(series, f"_{name}")
    else:
        plot_split_predictions(data_dict)

"""Compare saved multi-window classification probabilities with a seed-matched RF."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.ensemble import RandomForestClassifier

from src.data.preparation_modules.multiwindow import forecast_tasks, task_name
from src.data.preparation_modules.rf import prepare_data_rf
from src.utils.classifier_compare_utils import mean_seed_metrics
from src.utils.metrics import classification_metrics


def read_best_predictions(run_dir, config):
    """Return observed test rows per classification task, keyed by forecast window."""
    path = Path(run_dir) / "predictions_test_best_1.npz"
    with np.load(path, allow_pickle=False) as archive:
        names = archive["task_names"].tolist()
        tasks = {task_name(h, m): (h, m) for h, m in forecast_tasks(config)}
        if len(names) != len(tasks) or set(names) != tasks.keys():
            raise ValueError(f"Classification tasks differ between {path} and config.yaml")
        origins = archive["origin_day"]
        if origins.ndim != 1 or not np.isfinite(origins).all() or np.any(np.diff(origins) <= 0):
            raise ValueError(f"Invalid forecast origin order in {path}")
        scores, labels, valid = (archive[k] for k in ("score", "target", "valid_mask"))
        shape = (len(origins), len(names))
        if any(a.shape != shape for a in (scores, labels, valid)) or valid.dtype != bool:
            raise ValueError(f"Invalid prediction or mask dimensions in {path}")
        thresholds = archive["threshold"]
        if thresholds.shape != (len(names),) or not ((thresholds >= 0) & (thresholds <= 1)).all():
            raise ValueError(f"Invalid classification thresholds in {path}")

        frames = []
        for col, name in enumerate(names):
            mask = valid[:, col]
            y, p = labels[mask, col], scores[mask, col]
            if not len(y) or not np.isin(y, [0, 1]).all() or not ((p >= 0) & (p <= 1)).all():
                raise ValueError(f"Invalid observations for {name} in {path}")
            horizon, magnitude = tasks[name]
            frames.append(pd.DataFrame(dict(seed=int(config.seed), Tfore=horizon, Mf=magnitude,
                                            origin_day=origins[mask], target=y.astype(int),
                                            score=p, threshold=thresholds[col])))
    return pd.concat(frames, ignore_index=True)


def load_experiment_predictions(runs_dir, prefix, rf_config, seeds=None):
    """Read the requested seed runs and verify their classification data settings."""
    runs_dir = Path(runs_dir)
    available = {}
    for run in runs_dir.glob(f"{prefix}_seed_*"):
        suffix = run.name.removeprefix(f"{prefix}_seed_")
        if run.is_dir() and suffix.isdigit():
            available[int(suffix)] = run
    selected = sorted(available) if seeds is None else sorted(set(seeds))
    if not selected or set(selected) - available.keys():
        raise ValueError(f"Requested seeds {selected}, available for {prefix} in {runs_dir}: {sorted(available)}")

    frames = []
    expected_tasks = None
    for seed in selected:
        run = available[seed]
        config = OmegaConf.load(run / "config.yaml")
        if config.seed != seed or config.get("task_mode") == "regression":
            raise ValueError(f"Expected a classification run for seed {seed} in {run}")
        for field in ("dataset", "Twindow", "Mc", "dt", "context_len", "split_by_time", "split_dates"):
            if config.get(field) != rf_config.get(field):
                raise ValueError(f"RF and {run} differ in {field}")
        tasks = set(forecast_tasks(config))
        if expected_tasks is not None and tasks != expected_tasks:
            raise ValueError(f"Forecast tasks differ across seeds in {run}")
        expected_tasks = tasks
        frames.append(read_best_predictions(run, config))
    return pd.concat(frames, ignore_index=True)


def evaluate_rf_windows(predictions, rf_config, data_dir):
    """Fit RF once per window/seed and form paired inputs for the bootstrap export."""
    windows, rows = [], []
    for (horizon, magnitude), window in predictions.groupby(["Tfore", "Mf"], sort=True):
        cfg = OmegaConf.merge(rf_config, {"Tfore": int(horizon), "Mf": float(magnitude), "save_dir": None})
        _, features, x_train, x_val, x_test, y_train, y_val, y_test = prepare_data_rf(cfg, data_dir)
        test_origins = features.attrs["split_origins"]["test"]
        models = {name: {"y_true": y_test, "seed_probs": [], "seed_metrics": []} for name in ("RF", "EM-EQF")}

        for seed, samples in window.groupby("seed", sort=True):
            if not np.array_equal(test_origins, samples.origin_day) or not np.array_equal(y_test, samples.target):
                raise ValueError(f"RF and EM-EQF test origins or labels differ for {horizon}d M{magnitude} seed {seed}")
            rf = RandomForestClassifier(n_estimators=100, random_state=int(seed))
            rf.fit(x_train, y_train)
            rf_threshold = classification_metrics(y_val, rf.predict_proba(x_val)[:, 1],
                                                  apply_sigmoid=False)["threshold"]
            for name, score, threshold in (
                ("RF", rf.predict_proba(x_test)[:, 1], rf_threshold),
                ("EM-EQF", samples.score.to_numpy(), samples.threshold.iloc[0]),
            ):
                metrics = classification_metrics(y_test, score, threshold=float(threshold), apply_sigmoid=False)
                metrics["brier"] = float(np.mean((score - y_test) ** 2))
                models[name]["seed_probs"].append(score)
                models[name]["seed_metrics"].append(metrics)
                rows.append(dict(Tfore=horizon, Mf=magnitude, seed=seed, model=name, n_test=len(y_test), **metrics))
        for result in models.values():
            result["y_prob"] = np.mean(result["seed_probs"], axis=0, dtype=np.float64)
            result["metrics"] = mean_seed_metrics(result["seed_metrics"])
        windows.append(dict(Tfore=horizon, Mf=magnitude, models=models))
    return windows, pd.DataFrame(rows)

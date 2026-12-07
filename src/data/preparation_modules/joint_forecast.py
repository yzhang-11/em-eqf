"""Join separately constructed classification and regression examples by forecast origin."""
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset

from src.data import event_loader
from src.data.normalization import resolve_magnitude_bounds
from src.data.sampling import EpochShuffleSampler
from .common import _loader_runtime_kwargs, _resolve_subset_base_indices
from .core import prepare_data
from .multiwindow import prepare_multiwindow_data


class JointForecastDataset(Dataset):
    def __init__(self, classification, regression, regression_origins, mag_bounds):
        self.classification = classification
        self.regression = regression
        self.mag_bounds = mag_bounds
        self.task_names = classification.task_names if classification is not None else []
        class_origins = classification.forecast_origins if classification is not None else []
        self.forecast_origins = np.union1d(class_origins, regression_origins)
        n = len(self.forecast_origins)
        self.class_indices = np.full(n, -1, dtype=int)
        self.reg_indices = np.full(n, -1, dtype=int)
        width = len(self.task_names) + int(regression is not None)
        self.targets = np.zeros((n, width), dtype=np.float32)
        self.valid_mask = np.zeros((n, width), dtype=bool)
        if classification is not None:
            rows = np.searchsorted(self.forecast_origins, class_origins)
            self.class_indices[rows] = np.arange(len(rows))
            self.targets[rows, :len(self.task_names)] = classification.targets
            self.valid_mask[rows, :len(self.task_names)] = classification.valid_mask
        if regression is not None:
            rows = np.searchsorted(self.forecast_origins, regression_origins)
            self.reg_indices[rows] = np.arange(len(rows))
            self.targets[rows, -1] = [y for _, y in regression]
            self.valid_mask[rows, -1] = True

    def __len__(self):
        return len(self.forecast_origins)

    def __getitem__(self, i):
        histories = {}
        if self.class_indices[i] >= 0:
            histories["classification"] = self.classification[self.class_indices[i]][0]
        if self.reg_indices[i] >= 0:
            histories["regression"] = self.regression[self.reg_indices[i]][0]
        return histories, self.targets[i], self.valid_mask[i]


def collate_joint(batch, *, dtype=torch.float32):
    histories, targets, masks = zip(*batch)
    inputs = {}
    for branch in ("classification", "regression"):
        rows = [i for i, item in enumerate(histories) if branch in item]
        if rows:
            padded, _ = event_loader.collate_fn(((histories[i][branch], 0) for i in rows), dtype=dtype)
            inputs[branch] = (torch.tensor(rows), padded)
    return inputs, torch.as_tensor(np.stack(targets), dtype=dtype), torch.from_numpy(np.stack(masks))


def prepare_joint_data(args, base_dir):
    mode = args.task_mode
    if mode not in ("joint", "classification", "regression"):
        raise ValueError(f"Unknown joint forecast task_mode: {mode}")
    if not args.split_by_time or not args.get("split_dates") or args.get("use_sampler", False):
        raise ValueError("Joint forecasts require chronological date splits and unweighted sampling")
    if args.get("regression_target", "maximum") != "maximum":
        raise ValueError("Joint regression predicts the future maximum magnitude")

    class_sets = [None] * 3
    reg_sets = [None] * 3
    reg_origins = [()] * 3
    if mode != "regression":
        clf_cfg = OmegaConf.merge(args, {"train_shuffle": False})
        df, *loaders, _ = prepare_multiwindow_data(clf_cfg, base_dir)
        class_sets = [loader.dataset for loader in loaders]
        fit_cfg = clf_cfg
    if mode != "classification":
        reg_cfg = OmegaConf.merge(args, args.regression_window, {"task_type": "regression", "train_shuffle": False})
        if args.get("save_dir"):
            reg_cfg.save_dir = str(Path(args.save_dir) / "regression")
        df, *loaders, root = prepare_data(reg_cfg, base_dir)
        reg_sets = [loader.dataset for loader in loaders]
        reg_origins = [root.forecast_origins[_resolve_subset_base_indices(split)] for split in reg_sets]
        if mode == "joint" and (clf_cfg.stats != reg_cfg.stats or clf_cfg.input_source_sha256 != reg_cfg.input_source_sha256):
            raise ValueError("Both branches must use the same catalogue and training normalization")
        fit_cfg = reg_cfg
    for key in ("stats", "normalization_fit_end", "input_source_sha256"):
        args[key] = fit_cfg[key]
    bounds = resolve_magnitude_bounds(args)
    loaders = []
    for i, (cls, reg, origins) in enumerate(zip(class_sets, reg_sets, reg_origins)):
        dataset = JointForecastDataset(cls, reg, origins, bounds)
        sampler = None
        if i == 0 and args.get("train_shuffle", False):
            sampler = EpochShuffleSampler(dataset, args.get("train_shuffle_seed", args.seed))
        loaders.append(event_loader.get_dataloader(
            dataset, args.batch_size, shuffle=False, sampler=sampler, task_type="joint_forecast",
            collate_batch=collate_joint, **_loader_runtime_kwargs(args),
        ))
    train_loader, val_loader, test_loader = loaders
    return df, train_loader, val_loader, test_loader, train_loader.dataset

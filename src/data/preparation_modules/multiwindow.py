"""Shared event histories with separately observed forecast periods per task."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data import event_loader
from src.data.event_pipeline import load_event_windows_with_cache
from src.data.sampling import EpochShuffleSampler
from .common import (_build_train_subset_local_indices, _loader_runtime_kwargs,
                     _resolve_train_subset_ratio, _target_period_indices, _window_options)
from .core import set_catalog_statistics


def forecast_tasks(args):
    tasks = []
    for spec in args.forecast_tasks:
        h, m = float(spec.Tfore), float(spec.Mf)
        if not h.is_integer() or h <= 0 or not np.isfinite(m) or m < args.Mc:
            raise ValueError(f"Invalid forecast task Tfore={h}, Mf={m} for Mc={args.Mc}")
        tasks.append((int(h), m))
    if not tasks or len(tasks) != len(set(tasks)):
        raise ValueError("forecast_tasks must contain distinct (Tfore, Mf) pairs")
    return tasks


def task_name(horizon, magnitude):
    return f"tf_{horizon}_mf_{str(magnitude).replace('.', 'p')}"


def exceedance_targets(origins, times, magnitudes, tasks):
    """An event at the origin counts, an event at the right boundary does not."""
    columns = []
    for horizon, magnitude in tasks:
        events = np.sort(times[magnitudes >= magnitude])
        columns.append(np.searchsorted(events, origins + horizon) > np.searchsorted(events, origins))
    return np.column_stack(columns)


class MultiWindowDataset(Dataset):
    def __init__(self, histories, indices, origins, targets, valid, names):
        self.histories = histories
        self.indices = indices
        self.forecast_origins = origins[indices]
        self.valid_mask = valid[indices]
        self.targets = (targets[indices] & self.valid_mask).astype(np.float32)
        self.task_names = names

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        history = [self.histories[field][i] for field in event_loader.HISTORY_ARRAY_FIELDS]
        return history, self.targets[index], self.valid_mask[index]


def collate_multiwindow(batch, *, dtype=torch.float32):
    histories, targets, masks = zip(*batch)
    x, y = event_loader.collate_fn(zip(histories, np.asarray(targets).tolist()), dtype=dtype)
    return x, y, torch.from_numpy(np.stack(masks))


def prepare_multiwindow_data(args, base_dir):
    tasks = forecast_tasks(args)
    names = [task_name(h, m) for h, m in tasks]
    if not getattr(args, "split_dates", None) or not args.split_by_time:
        raise ValueError("Multi-window targets require chronological split_dates")
    if getattr(args, "context_len", 0) or getattr(args, "use_sampler", False):
        raise ValueError("Multi-window BCE uses context_len=0 and unweighted origin sampling")
    args.task_type = "multiwindow_classification"
    opts = _window_options(args)
    # The shortest horizon supplies the union of origins, even at the catalogue end.
    bundle = load_event_windows_with_cache(
        base_dir, Mc=args.Mc, Mf=min(m for _, m in tasks), Twindow=args.Twindow,
        Tfore=min(h for h, _ in tasks), dt=args.dt, context_len=0, **opts,
    )
    df = bundle.df
    set_catalog_statistics(args, df, opts["fit_end"])
    origins = np.array([s["t"] for s in bundle.samples_list])
    targets = exceedance_targets(origins, df.t.to_numpy(), df.Magnitude.to_numpy(), tasks)
    masks = np.zeros((3, len(origins), len(tasks)), dtype=bool)
    train_ratio = _resolve_train_subset_ratio(args)
    for col, (horizon, _) in enumerate(tasks):
        candidates = event_loader.generate_time_array(df, args.Twindow, horizon, args.dt)
        if not np.array_equal(origins[:len(candidates)], candidates):
            raise ValueError("Forecast horizons must use the same origin grid")
        save_dir = getattr(args, "save_dir", None)
        split_args = SimpleNamespace(Tfore=horizon, split_dates=args.split_dates, split_by_time=True,
                                     save_dir=Path(save_dir) / names[col] if save_dir else None)
        for split, idx in enumerate(_target_period_indices(candidates, split_args)):
            if split == 0 and train_ratio < 1:
                selected = _build_train_subset_local_indices(total=len(idx), ratio=train_ratio,
                                                             by_time=True, seed=args.seed)
                idx = idx[selected]
            masks[split, idx, col] = True

    loaders = []
    for split, valid in enumerate(masks):
        indices = np.flatnonzero(valid.any(axis=1))
        dataset = MultiWindowDataset(bundle.array_dict["history"], indices, origins, targets, valid, names)
        if not dataset.valid_mask.any(axis=0).all():
            raise ValueError(f"At least one task has no observed origins in split {split}")
        sampler = EpochShuffleSampler(dataset, args.seed) if split == 0 and getattr(args, "train_shuffle", False) else None
        loaders.append(event_loader.get_dataloader(
            dataset, batch_size=args.batch_size, shuffle=False, sampler=sampler, task_type=args.task_type,
            collate_batch=collate_multiwindow, **_loader_runtime_kwargs(args),
        ))
    train_loader, val_loader, test_loader = loaders
    return df, train_loader, val_loader, test_loader, train_loader.dataset

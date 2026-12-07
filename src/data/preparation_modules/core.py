from omegaconf import OmegaConf

from src.data.event_pipeline import load_event_windows_for_task
from src.data.normalization import resolve_magnitude_bounds
from src.data.preprocessing import calculate_catalog_statistics
from src.data.sampling import EpochShuffleSampler

from .common import (_loader_runtime_kwargs, _maybe_apply_train_subset, _resolve_subset_base_indices,
                     _split_with_event_loader, _window_options)


def set_catalog_statistics(args, df, fit_end):
    fit_catalog = df if fit_end is None else df.loc[df.t < fit_end]
    args.stats = OmegaConf.create(calculate_catalog_statistics(fit_catalog))
    if fit_end is not None:
        args.normalization_fit_end = fit_end
        args.input_source_sha256 = df.attrs["source_sha256"]


def prepare_data(args, base_dir):
    import src.data.event_loader as loader

    args.task_type = getattr(args, "task_type", "classification")
    mag_min, mag_max = resolve_magnitude_bounds(args)
    event_bundle = load_event_windows_for_task(
        base_dir=base_dir,
        task_type=args.task_type,
        Mc=args.Mc,
        Mf=args.Mf,
        Twindow=args.Twindow,
        Tfore=args.Tfore,
        dt=args.dt,
        context_len=getattr(args, 'context_len', 0),
        **_window_options(args),
    )
    df = event_bundle.df
    set_catalog_statistics(args, df, _window_options(args).get("fit_end"))

    dataset = loader.EventDataset(
        event_bundle.array_dict,
        args.Mf,
        task_type=args.task_type,
        mag_min=mag_min,
        mag_max=mag_max,
        forecast_origins=[sample["t"] for sample in event_bundle.samples_list],
    )
    train_set, val_set, test_set = _split_with_event_loader(
        dataset,
        task_type=args.task_type,
        loader_module=loader,
        args=args,
    )
    train_set = _maybe_apply_train_subset(
        train_set,
        args,
        args.task_type,
        loader_module=loader,
    )
    target = getattr(args, "regression_target", "maximum")
    if target == "persistence_residual" and getattr(args, "model", None) != "reg_baselines":
        args.residual_stats = dataset.use_persistence_residual(
            _resolve_subset_base_indices(train_set), args.Tfore, args.Twindow,
            stats=getattr(args, "residual_stats", None),
        )
    elif target != "maximum":
        raise ValueError(f"Unsupported regression_target {target!r} for {args.model}")

    if getattr(args, 'use_sampler', False) and args.task_type == "classification":
        sampler = loader.get_balanced_sampler(train_set, seed=getattr(args, "seed", 0))
    elif (
        args.task_type == "regression"
        and getattr(args, "train_shuffle", False)
        and getattr(args, "model", None) != "reg_baselines"
    ):
        shuffle_seed = getattr(args, "train_shuffle_seed", getattr(args, "seed", 0))
        sampler = EpochShuffleSampler(train_set, seed=shuffle_seed)
    else:
        sampler = None

    loader_kwargs = _loader_runtime_kwargs(args)
    if getattr(args, "model", None) == "reg_baselines":
        import torch
        # Preserve catalog precision when testing membership at the persistence boundary.
        loader_kwargs["dtype"] = torch.float64
    train_loader = loader.get_dataloader(
        train_set,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=sampler,
        task_type=args.task_type,
        **loader_kwargs,
    )
    val_loader = loader.get_dataloader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        task_type=args.task_type,
        **loader_kwargs,
    )
    test_loader = loader.get_dataloader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        task_type=args.task_type,
        **loader_kwargs,
    )
    return df, train_loader, val_loader, test_loader, dataset

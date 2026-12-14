import logging
import os
import shutil

import torch
from torch.utils.tensorboard import SummaryWriter

import src.train.config_setup as config_setup
import src.train.trainer as trainer
from src.models.builders import ModelBuilder
from .common import build_metrics_filename, build_test_checkpoint_path, resolve_test_threshold, save_metrics
from .data_factory import get_model_and_data

LOGGER = logging.getLogger(__name__)


def _safe_event_count(args, key):
    value = getattr(args, key, 0)
    if value is None:
        return 0
    return int(value)


def load_resume_checkpoint(args, device):
    resume_path = getattr(args, "resume_path", None)
    if not resume_path:
        LOGGER.info("No resume path provided. Training will start from scratch.")
        return None
    if not os.path.exists(resume_path):
        if getattr(args, "split_dates", None):
            raise FileNotFoundError(f"Pretraining checkpoint not found: {resume_path}")
        LOGGER.warning("Resume path '%s' not found. Training will start from scratch.", resume_path)
        return None

    LOGGER.info("Loading checkpoint from: %s", resume_path)
    return torch.load(resume_path, map_location=device, weights_only=False)


def _run_magnitude_baselines(args, device):
    from omegaconf import OmegaConf

    from src.models.tpp.magnitude_baselines import select_magnitude_parameters

    args.event_drop_prob = 0.0
    train_step, _, train_loader, val_loader, test_loader = get_model_and_data(
        args, f"data/{args.dataset}", device
    )
    grid = select_magnitude_parameters(args, val_loader)
    model = ModelBuilder.by_name(args.model)()(args, device)
    model.fit(train_loader)
    _, metrics = train_step.test(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        nll_kwargs={"reduction": model.reduction, "report_both": True},
    )
    if grid:
        metrics["validation_nll_per_event"] = grid
        metrics["selected_parameters"] = {key: getattr(args, key) for key in grid}
    for split in ("train", "val", "test"):
        metrics[f"num_events_{split}"] = _safe_event_count(args, f"num_events_{split}")
    if model.training_b is not None:
        metrics["training_b"] = model.training_b
    OmegaConf.save(args, os.path.join(args.save_dir, "config.yaml"))
    save_metrics(args.save_dir, "metrics_magnitude.json", metrics)


def run_train(args_cli, args, device):
    if args.model == "sliding_window_magnitude":
        return _run_magnitude_baselines(args, device)
    config_path = f"{args.save_dir}/config.yaml"
    src_cfg = os.path.abspath(str(args_cli.config))
    dst_cfg = os.path.abspath(config_path)
    if src_cfg != dst_cfg:
        shutil.copy(args_cli.config, config_path)
    writer = SummaryWriter(log_dir=os.path.join(args.save_dir, "tensorboard"))
    try:
        _train_step, _df, train_loader, val_loader, _test_loader = get_model_and_data(args, f"data/{args.dataset}", device)
        checkpoint = load_resume_checkpoint(args, device)

        model, criterion, optimizer, scheduler, args = config_setup.setup_config(
            args,
            device,
            train_dataloader=train_loader,
            checkpoint=checkpoint,
            restore_weights=(checkpoint is not None),
        )

        trainer.train_and_save(
            args=args,
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            train_loader=train_loader,
            val_loader=val_loader,
            save_dir=args.save_dir,
            device=device,
            index=1,
            writer=writer,
            start_epoch=int(getattr(args, "start_epoch", 0)),
            best_val_loss=float(getattr(args, "best_val_loss", float("inf"))),
        )
    finally:
        writer.close()


def run_test(args_cli, args, device):
    test_reduction = getattr(args_cli, "test_reduction", None)
    test_precision = getattr(args_cli, "test_precision", None)
    if test_reduction is not None and getattr(args, "task_type", None) != "tpp":
        raise ValueError("--test_reduction requires a TPP model")
    if test_precision is not None and args.model.lower() not in {"etas", "etas_zhuang"}:
        raise ValueError("--test_precision requires etas or etas_zhuang")
    if args.model == "sliding_window_magnitude":
        if test_reduction is not None:
            args.loss_reduction = test_reduction
        return _run_magnitude_baselines(args, device)
    checkpoint_path = build_test_checkpoint_path(args_cli, args.save_dir)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    baseline_method = getattr(args, "baseline_method", "all")
    args = config_setup.load_args_from_checkpoint(args, checkpoint)
    if test_precision is not None:
        args.use_double_precision = test_precision == "fp64"
        LOGGER.info("Overriding ETAS evaluation precision to %s", test_precision)
    args.testing = True
    output_dir = args.save_dir
    weight = getattr(args_cli, "persistence_weight", None)
    if weight is not None:
        if getattr(args, "regression_target", "maximum") != "maximum" or getattr(args, "persistence_residual", False):
            raise ValueError("--persistence_weight requires a direct maximum-magnitude checkpoint")
        checkpoint_name = os.path.splitext(os.path.basename(checkpoint_path))[0]
        output_dir = os.path.join(output_dir, f"{checkpoint_name}_persistence_{weight}")
        os.makedirs(output_dir, exist_ok=True)
        args.save_dir = output_dir
    if args.model == "reg_baselines":
        args.baseline_method = baseline_method
        if baseline_method != "all":
            output_dir = os.path.join(args.save_dir, baseline_method)
            os.makedirs(output_dir, exist_ok=True)
    args.minibatch_training = False
    args.load_specific_parts = None
    args.use_sampler = False
    args.train_shuffle = False
    args.model = args.model.lower()
    if getattr(args, "task_type", None) == "tpp" and getattr(args, "event_drop_prob", 0.0):
        LOGGER.info("Disabling train-time TPP event dropping during evaluation.")
        args.event_drop_prob = 0.0

    train_step, _df, train_loader, val_loader, test_loader = get_model_and_data(args, f"data/{args.dataset}", device)
    model, criterion, optimizer, scheduler, args = config_setup.setup_config(
        args,
        device,
        train_dataloader=train_loader,
        checkpoint=checkpoint,
        restore_weights=True,
    )

    if weight is not None:
        metrics = train_step.evaluate_persistence_blend(
            model, train_loader, val_loader, test_loader, device, output_dir, args.Tfore, args.Twindow, weight,
        )
    elif args.task_type == "tpp":
        test_options = [option for option in (test_reduction, test_precision) if option is not None]
        if test_options:
            output_dir = os.path.join(output_dir, "_".join(["test", *test_options]))
            os.makedirs(output_dir, exist_ok=True)
        test_nll_kwargs = {
            "reduction": test_reduction or getattr(args, "loss_reduction", None),
        }
        _results, metrics = train_step.test(
            model=model,
            criterion=criterion,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            save_dir=output_dir,
            nll_kwargs=test_nll_kwargs,
        )
        metrics["num_events_train"] = _safe_event_count(args, "num_events_train")
        metrics["num_events_val"] = _safe_event_count(args, "num_events_val")
        metrics["num_events_test"] = _safe_event_count(args, "num_events_test")
    else:
        test_kwargs = {
            "model": model,
            "criterion": criterion,
            "data_loader": test_loader,
            "device": device,
            "save_dir": output_dir,
        }
        if args.task_type in {"classification", "multiwindow_classification"} or (
            args.task_type == "joint_forecast" and args.task_mode != "regression"
        ):
            test_kwargs["threshold"] = resolve_test_threshold(args_cli, checkpoint)
        if args.task_type in {"multiwindow_classification", "joint_forecast"}:
            suffix = build_metrics_filename(args_cli).removeprefix("metrics_").removesuffix(".json")
            test_kwargs["prediction_filename"] = f"predictions_{suffix}.npz"
            test_kwargs.update(train_loader=train_loader, val_loader=val_loader)

        test_loss, metrics = train_step.test(**test_kwargs)
        LOGGER.info("Test loss: %s", test_loss)
        if hasattr(train_step, "visualize_results"):
            train_step.visualize_results(model, train_loader, val_loader, test_loader, device, output_dir)

    metrics_name = build_metrics_filename(args_cli)
    save_metrics(output_dir, metrics_name, metrics)
    torch.cuda.empty_cache()

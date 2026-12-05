import importlib
import logging
import os

import torch
from omegaconf import OmegaConf
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from .model_routing import get_train_step_module, is_tpp_family
from .early_stopping import EarlyStopping
from src.data.sampling import set_loader_epoch

logger = logging.getLogger(__name__)


def step_scheduler(scheduler, event: str, *, val_loss=None):
    from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau

    mode_map = {
        "step": "step",
        "update": "step",
        "epoch": "epoch",
        "epoch_end": "epoch",
    }
    if event not in mode_map:
        raise ValueError("event must be one of {'step','update','epoch','epoch_end'}")
    mode = mode_map[event]

    if isinstance(scheduler, ReduceLROnPlateau):
        if mode == "epoch":
            if val_loss is None:
                raise ValueError("ReduceLROnPlateau requires a validation loss at epoch end.")
            scheduler.step(val_loss)
    elif isinstance(scheduler, LRScheduler) or hasattr(scheduler, "step"):
        if mode == "step":
            scheduler.step()
    else:
        raise ValueError(f"Unsupported scheduler type: {type(scheduler)}")


def _resolve_train_validate(model_name):
    module_name = get_train_step_module(model_name)
    module = importlib.import_module(f".{module_name}", package=__package__)
    return module.train, module.validate


def _parse_save_epochs(raw_save_epochs):
    if raw_save_epochs is None:
        return set()

    if isinstance(raw_save_epochs, str):
        try:
            return {int(x.strip()) for x in raw_save_epochs.split(",") if x.strip()}
        except Exception:
            return set()

    try:
        return {int(x) for x in raw_save_epochs}
    except Exception:
        return set()


def _maybe_log_etas_params(model, model_name: str, epoch: int, *, enabled: bool = True):
    if not enabled:
        return
    if str(model_name).lower() not in {"etas", "etas_zhuang"}:
        return
    model_obj = getattr(model, "module", model)
    if not hasattr(model_obj, "print_params"):
        return
    logger.info("ETAS params at epoch %s:", epoch)
    model_obj.print_params()


def _has_param_metrics(metrics: dict | None) -> bool:
    if not isinstance(metrics, dict):
        return False
    return any(str(key).startswith("param_") for key in metrics)


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_val_loss, *, early_stopping=None):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "best_val_loss": best_val_loss,
            "early_stopping_state": early_stopping.state_dict() if early_stopping is not None else None,
        },
        path,
    )
    logger.info("Checkpoint saved at %s", path)


def load_checkpoint(path, model, optimizer, scheduler, device):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint


def train_and_save(
    args,
    model,
    criterion,
    optimizer,
    scheduler,
    train_loader,
    val_loader,
    save_dir,
    device,
    index=1,
    writer=None,
    start_epoch=0,
    best_val_loss=float("inf"),
):
    train, validate = _resolve_train_validate(args.model)

    os.makedirs(save_dir, exist_ok=True)
    checkpoint_path = os.path.join(save_dir, f"checkpoint_interrupted_{index}.pth")
    save_epoch_set = _parse_save_epochs(getattr(args, "save_epochs", None))
    log_etas_params_each_epoch = bool(getattr(args, "log_etas_params_each_epoch", True))

    best_val_loss = float(best_val_loss)
    start_epoch = int(start_epoch)
    epoch = start_epoch
    early_stopping = EarlyStopping(
        patience=getattr(args, "early_stopping_patience", None),
        min_delta=getattr(args, "early_stopping_min_delta", 0.0),
        mode="min",
    )

    accumulation_steps = getattr(args, "accumulation_steps", 1)
    use_ema = getattr(args, "use_ema", False)
    ema_decay = getattr(args, "ema_decay", 0.999)
    max_grad_norm = float(getattr(args, "max_grad_norm", 3.0))

    train_metrics = {}
    val_metrics = {}

    if use_ema:
        # Interpolation preserves frozen floating-point weights exactly.
        ema_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay)).to(device)
        logger.info("Using EMA with decay %s", ema_decay)
    else:
        ema_model = None

    if os.path.exists(checkpoint_path):
        logger.info("Resuming training from checkpoint: %s", checkpoint_path)
        checkpoint = load_checkpoint(checkpoint_path, model, optimizer, scheduler, device)
        start_epoch = checkpoint.get("epoch", 0)
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        if checkpoint.get("early_stopping_state") and early_stopping.enabled:
            early_stopping.load_state_dict(checkpoint["early_stopping_state"])

    try:
        for epoch in range(start_epoch, args.epochs):
            set_loader_epoch(train_loader, epoch)
            logger.info("Epoch %s", epoch + 1)

            train_kwargs = {}
            if is_tpp_family(args.model):
                train_kwargs["use_amp"] = getattr(args, "use_amp", False)
            train_kwargs["max_grad_norm"] = max_grad_norm

            train_loss, train_metrics = train(
                train_loader,
                model,
                criterion,
                optimizer,
                scheduler,
                device,
                accumulation_steps,
                ema_model=ema_model,
                **train_kwargs,
            )
            val_loss, val_metrics = validate(
                val_loader,
                ema_model if use_ema and ema_model is not None else model,
                criterion,
                device,
            )

            if scheduler is not None:
                step_scheduler(scheduler, event="epoch", val_loss=val_loss)

            if writer:
                writer.add_scalar("Loss/train", train_loss, epoch)
                writer.add_scalar("Loss/val", val_loss, epoch)
                if optimizer is not None:
                    writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)
                for key, value in train_metrics.items():
                    writer.add_scalar(f"Metric/train/{key}", value, epoch)
                for key, value in val_metrics.items():
                    writer.add_scalar(f"Metric/val/{key}", value, epoch)

            current_state_dict = ema_model.module.state_dict() if use_ema and ema_model is not None else model.state_dict()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_path = os.path.join(save_dir, f"best_model_{index}.pth")
                torch.save(
                    {
                        "model_state_dict": current_state_dict,
                        "val_loss": best_val_loss,
                        "train_metrics": train_metrics,
                        "val_metrics": val_metrics,
                        "hyperparameters": OmegaConf.to_container(args, resolve=True),
                    },
                    best_model_path,
                )
                logger.info("New best validation loss: %.4f, saved to %s", best_val_loss, best_model_path)

            last_model_path = os.path.join(save_dir, f"last_model_{index}.pth")
            save_data_last = {
                "model_state_dict": current_state_dict,
                "val_loss": val_loss,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "hyperparameters": OmegaConf.to_container(args, resolve=True),
            }
            torch.save(save_data_last, last_model_path)
            logger.info("Last model at epoch %s saved to %s", epoch + 1, last_model_path)

            current_epoch = epoch + 1
            if current_epoch in save_epoch_set:
                epoch_model_path = os.path.join(save_dir, f"epoch_{current_epoch}_model_{index}.pth")
                save_data_epoch = dict(save_data_last)
                save_data_epoch["epoch"] = current_epoch
                torch.save(save_data_epoch, epoch_model_path)
                logger.info("Saved epoch %s snapshot to %s", current_epoch, epoch_model_path)

            _maybe_log_etas_params(
                ema_model if use_ema and ema_model is not None else model,
                args.model,
                current_epoch,
                enabled=log_etas_params_each_epoch and not _has_param_metrics(train_metrics),
            )

            if early_stopping.step(val_loss, current_epoch):
                logger.info(
                    "Early stopping triggered at epoch %s (best epoch: %s, best val loss: %.6f)",
                    current_epoch,
                    early_stopping.state.best_epoch,
                    early_stopping.state.best_value,
                )
                break

    except KeyboardInterrupt:
        logger.warning("Training interrupted. Saving current state...")
        save_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            scheduler,
            epoch,
            best_val_loss,
            early_stopping=early_stopping,
        )

    return best_val_loss, {"train_metrics": train_metrics, "val_metrics": val_metrics}

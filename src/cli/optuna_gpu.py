"""Schedule isolated Optuna trial processes on the configured CUDA devices."""

import argparse
import asyncio
import json
import logging
import os
from pathlib import Path
import sys
import tempfile

import optuna
from omegaconf import OmegaConf
from optuna.trial import TrialState

LOGGER = logging.getLogger(__name__)


def gpu_slots(args_cli, args):
    cfg = args.get("optuna") or {}
    ids = getattr(args_cli, "gpu_ids", None)
    if ids is None:
        ids = cfg.get("gpu_ids")
    if isinstance(ids, str):
        ids = ids.split(",")
    maximum = getattr(args_cli, "max_parallel", None)
    maximum = cfg.get("max_parallel") if maximum is None else maximum
    per_gpu = getattr(args_cli, "jobs_per_gpu", None)
    per_gpu = cfg.get("jobs_per_gpu") if per_gpu is None else per_gpu
    if ids is None and maximum is None and per_gpu is None:
        return []
    ids = [int(args.cuda_id)] if ids is None else [int(value) for value in ids]
    if not ids or min(ids) < 0 or len(ids) != len(set(ids)):
        raise ValueError("gpu_ids must contain distinct nonnegative CUDA device indices")
    per_gpu = 1 if per_gpu is None else int(per_gpu)
    maximum = len(ids) * per_gpu if maximum is None else int(maximum)
    if min(per_gpu, maximum) < 1:
        raise ValueError("jobs_per_gpu and max_parallel must both be positive")
    return (ids * per_gpu)[:maximum]


async def _run_trial_process(request, trial_dir, gpu):
    env = os.environ.copy()
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if request["cli"]["optuna_dry_run"]:
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif visible is None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    elif visible:
        env["CUDA_VISIBLE_DEVICES"] = visible.split(",")[gpu].strip()
    trial_dir.mkdir(parents=True, exist_ok=True)
    log_path = trial_dir / "run.log"
    with log_path.open("a") as log, tempfile.NamedTemporaryFile(mode="r") as result:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "src.cli.optuna_gpu", result.name,
            stdin=asyncio.subprocess.PIPE, stdout=log, stderr=log, env=env,
        )
        try:
            await proc.communicate(json.dumps(request).encode())
        except asyncio.CancelledError:
            if proc.returncode is None:
                try:
                    proc.terminate()
                except ProcessLookupError:
                    pass
            await proc.wait()
            raise
        if proc.returncode:
            raise RuntimeError(f"Trial {request['number']} on GPU {gpu} exited with {proc.returncode}. See {log_path}")
        return json.load(result)


async def run_gpu_trials(study, slots, n_trials, args, args_cli, profile, search_space):
    from .optuna_workflow import suggest_from_spec

    base_config = OmegaConf.to_container(args, resolve=True)
    suffix = f"_{profile}" if profile else ""
    remaining = iter(range(n_trials))
    stop_dispatch = asyncio.Event()

    async def run_slot(gpu):
        # All slots share one trial budget. Only this coordinator samples and writes to storage.
        for _ in remaining:
            if stop_dispatch.is_set():
                break
            trial = study.ask()
            try:
                params = {k: suggest_from_spec(trial, k, spec) for k, spec in search_space.items()}
                request = dict(config=base_config, cli=vars(args_cli), profile=profile,
                               number=trial.number, params=params)
                trial_dir = Path(args.save_dir) / "optuna_trials" / f"trial_{trial.number:04d}{suffix}"
                trial.set_user_attr("gpu_id", gpu)
                LOGGER.info("Dispatching trial %s | profile=%s | gpu=%s | log=%s",
                            trial.number, profile, gpu, trial_dir / "run.log")
                value, attrs = await _run_trial_process(request, trial_dir, gpu)
                for key, attr in attrs.items():
                    trial.set_user_attr(key, attr)
            except (Exception, asyncio.CancelledError):
                stop_dispatch.set()
                study.tell(trial, state=TrialState.FAIL)
                raise
            study.tell(trial, value)
            LOGGER.info("Finished trial %s | profile=%s | gpu=%s | score=%s",
                        trial.number, profile, gpu, value)

    outcomes = await asyncio.gather(*(run_slot(gpu) for gpu in slots[:n_trials]), return_exceptions=True)
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            raise outcome


def main():
    import torch
    from src.utils.logging_utils import setup_logging
    from .optuna_workflow import cfg_to_dict, objective_weighted_metrics, objective_weighted_metrics_dry_run

    request = json.load(sys.stdin)
    args = OmegaConf.create(request["config"])
    cli = argparse.Namespace(**request["cli"])
    setup_logging(level=args.get("log_level"))
    args.cuda_id = "0"  # CUDA_VISIBLE_DEVICES contains only the assigned GPU.
    args.cuda = torch.cuda.is_available()
    if not args.cuda and not cli.optuna_dry_run:
        raise RuntimeError(f"Assigned GPU {os.environ['CUDA_VISIBLE_DEVICES']} is unavailable")
    device = torch.device("cuda:0" if args.cuda else "cpu")
    if args.cuda:
        torch.cuda.set_device(device)
    LOGGER.info("Trial %s | CUDA_VISIBLE_DEVICES=%s", request["number"], os.environ["CUDA_VISIBLE_DEVICES"])
    torch.autograd.set_detect_anomaly(bool(args.get("detect_anomaly", False)))
    trial = optuna.trial.FixedTrial(request["params"], number=request["number"])
    objective = objective_weighted_metrics_dry_run if cli.optuna_dry_run else objective_weighted_metrics
    score = objective(trial, args, cli, device, cfg_to_dict(args.optuna), request["profile"])
    with open(sys.argv[1], "w") as result:
        json.dump([score, trial.user_attrs], result)


if __name__ == "__main__":
    main()

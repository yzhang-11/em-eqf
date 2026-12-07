import argparse
import asyncio
from collections import Counter

import optuna
import pytest
from omegaconf import OmegaConf

from src.cli import optuna_gpu


@pytest.mark.parametrize("fail_first", [False, True])
def test_gpu_slots_share_trial_budget_and_release_workers(tmp_path, monkeypatch, fail_first):
    args = OmegaConf.create({
        "save_dir": str(tmp_path),
        "optuna": {"gpu_ids": [0, 1], "max_parallel": 6, "jobs_per_gpu": 3},
    })
    cli = argparse.Namespace()
    slots = optuna_gpu.gpu_slots(cli, args)
    assert slots == [0, 1, 0, 1, 0, 1]
    assert optuna_gpu.gpu_slots(argparse.Namespace(gpu_ids="1", jobs_per_gpu=2), args) == [1, 1]
    assert optuna_gpu.gpu_slots(argparse.Namespace(max_parallel=3), args) == [0, 1, 0]

    active = Counter()
    peak = Counter()

    async def worker(request, trial_dir, gpu):
        active[gpu] += 1
        peak[gpu] = max(peak[gpu], active[gpu])
        await asyncio.sleep(0)
        active[gpu] -= 1
        assert trial_dir.name == f"trial_{request['number']:04d}_full_conv"
        if request["number"] == 0 and fail_first:
            raise RuntimeError("trial failed")
        return request["params"]["epochs"], {"objective_ckpt_select": "last"}

    monkeypatch.setattr(optuna_gpu, "_run_trial_process", worker)
    study = optuna.create_study()
    run = optuna_gpu.run_gpu_trials(study, slots, 9, args, cli, "full_conv",
                                    {"epochs": {"type": "categorical", "choices": [80, 100]}})
    if fail_first:
        with pytest.raises(RuntimeError, match="trial failed"):
            asyncio.run(run)
        assert len(study.trials) == 6
        assert study.trials[0].state == optuna.trial.TrialState.FAIL
    else:
        asyncio.run(run)
        assert len(study.trials) == 9
    assert peak == {0: 3, 1: 3}
    for trial in study.trials:
        if fail_first and trial.number == 0:
            continue
        assert trial.value == trial.params["epochs"]
        assert trial.state == optuna.trial.TrialState.COMPLETE
        assert trial.user_attrs["objective_ckpt_select"] == "last"

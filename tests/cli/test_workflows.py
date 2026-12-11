import json
from types import SimpleNamespace

import torch
import pytest
from omegaconf import OmegaConf

from src.cli import workflows


def test_persistence_blend_rejects_residual_checkpoint(tmp_path):
    args = OmegaConf.create(dict(model="reg_mixer_attnpl_t", regression_target="persistence_residual",
                                 save_dir=str(tmp_path)))
    torch.save({"hyperparameters": OmegaConf.to_container(args)}, tmp_path / "best_model_1.pth")
    cli = SimpleNamespace(ckpt_select="best", trial_index=1, persistence_weight=.1)
    with pytest.raises(ValueError, match="direct maximum-magnitude checkpoint"):
        workflows.run_test(cli, args, torch.device("cpu"))


class _DummyTrainStep:
    @staticmethod
    def test(**kwargs):
        assert kwargs["val_loader"] is None
        assert kwargs["test_loader"] is None
        return {}, {"nll_train_total": -1.0}


def test_run_test_tpp_handles_missing_num_events_test(monkeypatch, tmp_path):
    checkpoint_path = tmp_path / "best_model_1.pth"
    checkpoint = {
        "hyperparameters": {
            "model": "mixer_tpp",
            "task_type": "tpp",
            "dataset": "SCEDC",
            "save_dir": str(tmp_path),
        }
    }
    torch.save(checkpoint, checkpoint_path)

    args_cli = SimpleNamespace(
        ckpt_select="best",
        ckpt_epoch=None,
        trial_index=1,
        save_dir=str(tmp_path),
        no_val_threshold=False,
        threshold=None,
    )
    args = OmegaConf.create(
        {
            "save_dir": str(tmp_path),
            "model": "mixer_tpp",
            "task_type": "tpp",
            "dataset": "SCEDC",
            "use_all_data": True,
        }
    )

    captured = {}

    def _fake_get_model_and_data(runtime_args, base_path, device):
        runtime_args.num_events_train = 11
        runtime_args.num_events_val = 0
        return _DummyTrainStep, None, object(), None, None

    def _fake_setup_config(runtime_args, device, train_dataloader=None, checkpoint=None, restore_weights=True):
        return object(), None, None, None, runtime_args

    def _fake_save_metrics(save_dir, metrics_filename, metrics):
        captured["save_dir"] = save_dir
        captured["metrics_filename"] = metrics_filename
        captured["metrics"] = dict(metrics)

    monkeypatch.setattr(workflows, "get_model_and_data", _fake_get_model_and_data)
    monkeypatch.setattr(workflows.config_setup, "setup_config", _fake_setup_config)
    monkeypatch.setattr(workflows, "save_metrics", _fake_save_metrics)

    workflows.run_test(args_cli, args, torch.device("cpu"))

    assert captured["save_dir"] == str(tmp_path)
    assert captured["metrics_filename"] == "metrics_test_best_1.json"
    assert captured["metrics"]["num_events_train"] == 11
    assert captured["metrics"]["num_events_val"] == 0
    assert captured["metrics"]["num_events_test"] == 0


def test_etas_fp64_evaluation_overrides_checkpoint_precision(monkeypatch, tmp_path):
    args = OmegaConf.create(dict(model="etas", task_type="tpp", dataset="ChuanDian",
                                 save_dir=str(tmp_path), use_double_precision=False))
    torch.save({"hyperparameters": OmegaConf.to_container(args)}, tmp_path / "best_model_1.pth")
    cli = SimpleNamespace(ckpt_select="best", trial_index=1, test_precision="fp64",
                          test_reduction="per_time")

    def get_data(runtime_args, base_path, device):
        assert runtime_args.use_double_precision is True
        return _DummyTrainStep, None, object(), None, None

    def setup_model(runtime_args, device, **kwargs):
        assert runtime_args.use_double_precision is True
        return object(), None, None, None, runtime_args

    monkeypatch.setattr(workflows, "get_model_and_data", get_data)
    monkeypatch.setattr(workflows.config_setup, "setup_config", setup_model)

    workflows.run_test(cli, args, torch.device("cpu"))

    metrics_path = tmp_path / "test_per_time_fp64" / "metrics_test_best_1.json"
    assert json.loads(metrics_path.read_text())["nll_train_total"] == -1.0

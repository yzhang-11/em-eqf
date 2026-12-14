import csv
import json
import sys

from omegaconf import OmegaConf

from scripts.run import run_grid
from scripts.summarize import summarize_grid


def test_run_grid_uses_model_from_base_config(tmp_path, monkeypatch):
    base = tmp_path / "base.yaml"
    base.write_text("model: lstm\nepochs: 300\n")
    experiment = tmp_path / "experiment.yaml"
    experiment.write_text(
        f"base_config: {base}\nexp_root: {tmp_path}\nexp_name: lstm_grid\n"
        "seeds: [0, 8]\n"
        "grid:\n  name_prefix: ''\n  points:\n"
        "    - name: aligned\n"
        "      overrides: {context_len: 1}\n"
    )
    captured = {}
    monkeypatch.setattr(run_grid, "execute_tasks", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(sys, "argv", ["run_grid.py", "--exp_config", str(experiment)])

    run_grid.main()

    assert captured["args"].model == "lstm"
    assert [task["run"] for task in captured["tasks"]] == ["aligned_seed_0", "aligned_seed_8"]
    for task in captured["tasks"]:
        cfg = OmegaConf.load(task["cfg_path"])
        assert dict(cfg) == {"model": "lstm", "epochs": 300, "seed": task["seed"], "context_len": 1}


def test_summarize_grid_keeps_missing_checkpoint_metrics_empty(tmp_path, monkeypatch):
    metrics = {
        "seed_0": {"best": 0.6},
        "seed_1": {"best": 0.8},
        "other_seed_0": {"last": 0.9},
    }
    for name, checkpoints in metrics.items():
        run_dir = tmp_path / "runs" / name
        run_dir.mkdir(parents=True)
        for checkpoint, score in checkpoints.items():
            (run_dir / f"metrics_test_{checkpoint}_1.json").write_text(json.dumps({"pr_auc": score}))
    (tmp_path / "summary.json").write_text(json.dumps([{"run": name} for name in metrics]))
    monkeypatch.setattr(
        sys, "argv",
        ["summarize_grid.py", "--exp_dir", str(tmp_path), "--metrics", "pr_auc", "--best_mode", "max"],
    )

    summarize_grid.main()

    reports = tmp_path / "shared/reports"
    with (reports / "grid_metrics_group_mean_std.csv").open(newline="") as stream:
        groups = {row["variant_name"]: row for row in csv.DictReader(stream)}
    with (reports / "grid_metrics_group_best.csv").open(newline="") as stream:
        best = {row["variant_name"]: row for row in csv.DictReader(stream)}
    assert groups[tmp_path.name]["n_metrics_found"] == "2"
    assert float(groups[tmp_path.name]["pr_auc_mean"]) == 0.7
    assert best[tmp_path.name]["best_run"] == "seed_1"
    assert groups["other"]["n_metrics_found"] == "0"
    assert best["other"]["best_run"] == ""

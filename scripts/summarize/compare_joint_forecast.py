"""Compare validation-best joint forecasts to their seed-matched single-task controls."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch


def read_results(root):
    rows = []
    for entry in json.loads((root / "summary.json").read_text()):
        path = root / "runs" / entry["run"]
        if entry["train_returncode"] or entry["test_returncodes"].get("best") != 0:
            raise ValueError(f"Incomplete best-checkpoint experiment: {path}")
        checkpoint = torch.load(path / "best_model_1.pth", map_location="cpu", weights_only=False)
        mode = checkpoint["hyperparameters"]["task_mode"]
        results = {"validation": checkpoint["val_metrics"],
                   "test": json.loads((path / "metrics_test_best_1.json").read_text())}
        for split, metrics in results.items():
            for key, value in metrics.items():
                group, _, metric = key.rpartition("/")
                if metric in ("auc", "pr_auc", "f1", "brier", "bce"):
                    branch = "classification"
                elif group == "regression" and metric in ("RMSE", "MAE", "R2", "PearsonR", "smooth_l1"):
                    branch = "regression"
                else:
                    continue
                rows.append(dict(seed=entry["seed"], split=split, branch=branch, task=group or "macro",
                                 metric=metric, mode=mode, value=value))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    results = read_results(args.experiment)
    keys = ["seed", "split", "branch", "task", "metric"]
    control = results[results["mode"] == results["branch"]].set_index(keys)["value"].rename("control")
    joint = results[results["mode"] == "joint"].set_index(keys)["value"].rename("joint")
    paired = pd.concat([control, joint], axis=1).reset_index()
    if paired[["control", "joint"]].isna().any().any():
        raise ValueError("Unpaired seed or missing metric")
    paired["delta"] = paired["joint"] - paired["control"]
    lower = paired["metric"].isin(["brier", "bce", "RMSE", "MAE", "smooth_l1"])
    paired["joint_wins"] = (lower & (paired.delta < 0)) | (~lower & (paired.delta > 0))
    summary = paired.groupby(keys[1:], as_index=False).agg(
        seeds=("seed", "nunique"), control=("control", "mean"), joint=("joint", "mean"),
        delta=("delta", "mean"), joint_wins=("joint_wins", "sum"))
    out = args.experiment / "shared" / "reports" / "best"
    out.mkdir(parents=True, exist_ok=True)
    paired.sort_values(keys).to_csv(out / "paired_by_seed.csv", index=False)
    summary.to_csv(out / "paired_summary.csv", index=False)
    print(summary[summary.task.isin(["macro", "regression"])].to_string(index=False, float_format="%.4f"))
    print(out)


if __name__ == "__main__":
    main()

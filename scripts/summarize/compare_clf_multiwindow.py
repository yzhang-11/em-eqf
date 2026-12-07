"""Pair best-checkpoint multi-window and single-window BCE results on identical origins."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.preparation_modules.core import prepare_data
from src.data.preparation_modules.multiwindow import forecast_tasks, task_name
from src.models.builders import ModelBuilder
from src.utils.metrics import classification_metrics
from src.utils.utils import set_seed


COMPARE = ("auc", "pr_auc", "f1", "precision", "recall", "fpr", "R", "brier", "bce")
LOWER_IS_BETTER = {"fpr", "brier", "bce"}


def read_best(run):
    return torch.load(run / "best_model_1.pth", map_location="cpu", weights_only=False)


def read_best_test(run):
    return json.loads((run / "metrics_test_best_1.json").read_text())


@torch.inference_mode()
def paired_results(joint_root, single_root, device):
    joint = {}
    for run in sorted((joint_root / "runs").glob("joint_seed_*")):
        checkpoint = read_best(run)
        cfg = OmegaConf.create(checkpoint["hyperparameters"])
        seed = int(cfg.seed)
        joint[seed] = (run, checkpoint["val_metrics"], read_best_test(run), cfg)
    if not joint:
        raise ValueError(f"No multi-window runs found in {joint_root}")
    tasks = forecast_tasks(next(iter(joint.values()))[3])
    rows = []
    for horizon, magnitude in tasks:
        name = task_name(horizon, magnitude)
        first = single_root / "runs" / f"{name}_seed_{min(joint)}"
        cfg = OmegaConf.create(read_best(first)["hyperparameters"])
        cfg.save_dir = None
        _, _, val_loader, test_loader, _ = prepare_data(cfg, f"data/{cfg.dataset}")
        batches = {}
        for split, loader in (("validation", val_loader), ("test", test_loader)):
            inputs, targets = zip(*loader)
            batches[split] = ([x.to(device) for x in inputs], torch.cat(targets))
        for seed, (run, multi_val, multi_test, multi_cfg) in joint.items():
            single = single_root / "runs" / f"{name}_seed_{seed}"
            for filename in ("forecast_origins.csv", "data_protocol.json"):
                if (run / name / filename).read_bytes() != (single / filename).read_bytes():
                    raise ValueError(f"Data splits differ for {single}")
            checkpoint = read_best(single)
            single_cfg = OmegaConf.create(checkpoint["hyperparameters"])
            if (int(single_cfg.seed) != seed or single_cfg.stats != cfg.stats
                    or multi_cfg.stats != cfg.stats or forecast_tasks(multi_cfg) != tasks):
                raise ValueError(f"Training configuration mismatch in {single} or {run}")
            model = ModelBuilder.by_name(single_cfg.model)()(single_cfg, device).to(device).eval()
            model.load_state_dict(checkpoint["model_state_dict"])
            single_val = checkpoint["val_metrics"]
            with np.load(run / "predictions_test_best_1.npz") as preds:
                col = preds["task_names"].tolist().index(name)
                mask = preds["valid_mask"][:, col]
                subset = test_loader.dataset
                np.testing.assert_array_equal(preds["origin_day"][mask], subset.dataset.forecast_origins[subset.indices])
                np.testing.assert_array_equal(preds["target"][mask, col], batches["test"][1])
                np.testing.assert_equal(preds["threshold"][col], multi_val[f"{name}/threshold"])
                joint_brier = np.mean((preds["score"][mask, col] - preds["target"][mask, col]) ** 2)
                np.testing.assert_allclose(joint_brier, multi_test[f"{name}/brier"], atol=1e-7)
            for split, baseline, multi in (("validation", single_val, multi_val),
                                            ("test", read_best_test(single), multi_test)):
                inputs, target = batches[split]
                logits = torch.cat([model(x).cpu() for x in inputs])
                recomputed = classification_metrics(target.numpy(), logits.numpy(), threshold=single_val["threshold"])
                for key in ("auc", "pr_auc", "f1", "threshold"):
                    np.testing.assert_allclose(recomputed[key], baseline[key], atol=1e-7)
                values = dict(baseline)
                values["bce"] = torch.nn.functional.binary_cross_entropy_with_logits(logits, target).item()
                values["brier"] = float(np.mean((expit(logits.numpy()) - target.numpy()) ** 2))
                both = {k.removeprefix(name + "/"): v for k, v in multi.items() if k.startswith(name + "/")}
                both["R"] = both["recall"] - both["fpr"]
                assert both["positives"] == int(target.sum()) and both["n"] == len(target)
                assert both["threshold"] == multi_val[f"{name}/threshold"]
                row = dict(split=split, Tfore=horizon, Mf=magnitude, seed=seed, n=len(target),
                           positives=both["positives"], single_threshold=values["threshold"],
                           joint_threshold=both["threshold"])
                for key in COMPARE:
                    row[f"single_{key}"] = values[key]
                    row[f"joint_{key}"] = both[key]
                    row[f"delta_{key}"] = both[key] - values[key]
                rows.append(row)
        print(f"Verified {name} across {len(joint)} seeds", flush=True)
    return pd.DataFrame(rows)


def summarize(frame, groups):
    records = []
    for index, subset in frame.groupby(groups):
        if not isinstance(index, tuple):
            index = (index,)
        for metric in COMPARE:
            delta = subset[f"delta_{metric}"]
            improvement = -delta if metric in LOWER_IS_BETTER else delta
            record = dict(zip(groups, index))
            record.update(metric=metric, seeds=len(delta), single_mean=subset[f"single_{metric}"].mean(),
                          single_std=subset[f"single_{metric}"].std(), joint_mean=subset[f"joint_{metric}"].mean(),
                          joint_std=subset[f"joint_{metric}"].std(), paired_delta=delta.mean(), delta_std=delta.std(),
                          joint_wins=int((improvement > 1e-12).sum()), ties=int((improvement.abs() <= 1e-12).sum()))
            records.append(record)
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint", type=Path, default=Path("experiments/clf_mixer_multiwindow_scratch_bce"))
    parser.add_argument("--single", type=Path, default=Path("experiments/clf_single_layer_windows_scratch_unfrozen"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    set_seed(0, use_deterministic_algorithms=True, deterministic_warn_only=True)
    rows = paired_results(args.joint, args.single, device)
    out = args.joint / "shared/reports/best"
    out.mkdir(exist_ok=True, parents=True)
    rows.to_csv(out / "paired_per_seed.csv", index=False)
    summarize(rows, ["split", "Tfore", "Mf"]).to_csv(out / "by_window.csv", index=False)
    metrics = [f"{mode}_{key}" for key in COMPARE for mode in ("joint", "single", "delta")]
    macro = rows.groupby(["split", "seed"])[metrics].mean().reset_index()
    summarize(macro, ["split"]).to_csv(out / "macro.csv", index=False)
    print(out.resolve())


if __name__ == "__main__":
    main()

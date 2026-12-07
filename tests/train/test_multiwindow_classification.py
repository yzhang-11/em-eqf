import json

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from src.cli.common import resolve_test_threshold
from src.data.preparation_modules.core import prepare_data
from src.data.preparation_modules.multiwindow import exceedance_targets, prepare_multiwindow_data
from src.train import multiwindow_train_step as step


def test_half_open_targets_and_inclusive_magnitude():
    targets = exceedance_targets(np.array([10., 20.]), np.array([20., 9., 10.]),
                                 np.array([5., 7., 4.]), [(10, 4.), (10, 5.), (20, 5.)])
    np.testing.assert_array_equal(targets, [[True, False, True], [True, True, True]])


@pytest.mark.parametrize("ratio", [1., .5])
def test_split_matches_each_single_window(tmp_path, ratio):
    raw = tmp_path / "raw"
    raw.mkdir()
    times = np.arange(1., 61.)
    pd.DataFrame(dict(t=times, Magnitude=3. + times % 4, Latitude=times,
                      Longitude=-times, Depth=4., dt=1.)).to_csv(raw / "events.csv", index=False)
    cfg = OmegaConf.create(dict(Mc=3., Twindow=4, dt=2, seed=1, batch_size=8, num_workers=0,
                                train_subset_ratio=ratio, split_by_time=True,
                                split_dates=dict(train_end="1970-01-21", validation_end="1970-02-10",
                                                 test_end="1970-03-02"),
                                forecast_tasks=[dict(Tfore=2, Mf=4.), dict(Tfore=6, Mf=5.)]))
    _, *joint, _ = prepare_multiwindow_data(cfg, tmp_path)
    assert any((~loader.dataset.valid_mask).any() for loader in joint)
    for col, task in enumerate(cfg.forecast_tasks):
        single = OmegaConf.merge(cfg, task, {"task_type": "classification"})
        _, *loaders, base = prepare_data(single, tmp_path)
        for multi_loader, single_loader in zip(joint, loaders):
            split = multi_loader.dataset
            indices = single_loader.dataset.indices
            mask = split.valid_mask[:, col]
            np.testing.assert_array_equal(split.forecast_origins[mask], base.forecast_origins[indices])
            np.testing.assert_array_equal(split.targets[mask, col], np.asarray(base.labels)[indices])
            for k, i in zip(np.flatnonzero(mask), indices):
                for joint_field, single_field in zip(split[k][0], base[i][0]):
                    np.testing.assert_array_equal(joint_field, single_field)


def test_masked_loss_accumulation_and_saved_thresholds(tmp_path, monkeypatch):
    x = torch.tensor([[-1.], [-.2], [0.], [.5], [1.]])
    y = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 0.], [0., 0.]])
    valid = torch.tensor([[1, 1], [1, 1], [1, 0], [1, 0], [1, 0]], dtype=torch.bool)
    dataset = TensorDataset(x, y, valid)
    dataset.valid_mask = valid.numpy()
    dataset.task_names = ["short", "long"]
    dataset.forecast_origins = np.arange(len(x))
    loader = DataLoader(dataset, batch_size=2)
    criterion = torch.nn.BCEWithLogitsLoss(reduction="none")
    model = torch.nn.Linear(1, 2)
    initial = model(x)
    per_task = torch.stack([criterion(initial[valid[:, i], i], y[valid[:, i], i]).mean() for i in range(2)])
    gradient = torch.autograd.grad(per_task.mean(), model.parameters())
    before = [p.detach().clone() for p in model.parameters()]
    loss, metrics = step.train(loader, model, criterion, torch.optim.SGD(model.parameters(), lr=.2),
                               None, "cpu", accumulation_steps=3)
    assert loss == pytest.approx(per_task.mean().item())
    assert metrics["long/bce"] == pytest.approx(per_task[1].item())
    for param, start, grad in zip(model.parameters(), before, gradient):
        torch.testing.assert_close(param, start - .2 * grad)
    _, val = step.validate(loader, model, criterion, "cpu")
    thresholds = resolve_test_threshold(None, {"hyperparameters": {"task_type": "multiwindow_classification"},
                                              "val_metrics": val})
    assert thresholds == {name: val[f"{name}/threshold"] for name in dataset.task_names}
    with pytest.raises(ValueError, match="every forecast task"):
        step.test(loader, model, criterion, "cpu", {"short": .5})
    plotted = {}
    original = step.plot_classification_distribution

    def capture(scores, labels, **kwargs):
        path = kwargs["save_path"].relative_to(tmp_path)
        plotted[path.parts] = np.asarray(labels)
        original(scores, labels, **kwargs)

    monkeypatch.setattr(step, "plot_classification_distribution", capture)
    _, fixed = step.test(loader, model, criterion, "cpu", {"short": 1., "long": 0.}, tmp_path,
                         prediction_filename="predictions_test_best_1.npz", train_loader=loader, val_loader=loader)
    assert fixed["short/recall"] == 0. and fixed["long/recall"] == 1.
    assert fixed["long/n"] == 2
    with np.load(tmp_path / "predictions_test_best_1.npz") as preds:
        np.testing.assert_array_equal(preds["threshold"], [1., 0.])
        np.testing.assert_array_equal(preds["valid_mask"], valid)
    for col, name in enumerate(dataset.task_names):
        folder = tmp_path / "test_best_1" / name
        values = json.loads((folder / "metrics_test.json").read_text())
        assert values == {key.split("/")[1]: v for key, v in fixed.items() if key.startswith(name + "/")}
        for split in ("train", "val", "test"):
            filename = f"{split}_pred_distribution.png"
            np.testing.assert_array_equal(plotted["test_best_1", name, filename], y[valid[:, col], col])
            assert (folder / filename).is_file()
        for filename in ("roc_curve.png", "pr_curve.png", "confusion_matrix.png"):
            assert (folder / filename).is_file()

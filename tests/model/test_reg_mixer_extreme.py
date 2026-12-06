import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from src.models.extreme_window import ExtremeWindowRegressor
from src.train.extreme_window_loss import ExtremeWindowLoss


def build_task(tail_mode, gpd_shape="learned"):
    # Exercise the actual decoder without a CUDA-only Mixer kernel.
    config = OmegaConf.create(dict(Mc=3, Mf=3, extreme_threshold=6.5, tail_mode=tail_mode, gpd_shape=gpd_shape))
    task = ExtremeWindowRegressor(None, None, None, config)
    objective = ExtremeWindowLoss(nn.SmoothL1Loss(reduction="none"), task.threshold, task.mag_min, task.mag_range)
    return task, objective


@pytest.mark.parametrize("mode,shape", [("regression", "learned"), ("gpd", 0.), ("gpd", "learned")])
def test_branch_routing_and_risk(mode, shape):
    task, objective = build_task(mode, shape)
    logits = torch.zeros(3, 3, requires_grad=True)
    target = (torch.tensor([5.8, 6.5, 7.1]) - 3) / 6
    parts = task.decode(logits)
    assert objective.extreme_mask(target).tolist() == [False, False, True]
    expected = torch.lerp(parts["ordinary_magnitude"], parts["extreme_magnitude"], parts["extreme_probability"])
    torch.testing.assert_close(parts["prediction"] * 6 + 3, expected)
    objective(parts, target).backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad[:2, 2]) == torch.count_nonzero(logits.grad[2:, 1]) == 0
    assert (logits.grad[:2, 1] != 0).all() and logits.grad[2, 2] != 0
    if mode == "gpd":
        torch.testing.assert_close(task.exceedance_probability(parts, 6.5), parts["extreme_probability"])
        assert (task.exceedance_probability(parts, 7.) < parts["extreme_probability"]).all()
        if shape == "learned":
            assert task.shape_logit.grad.isfinite() and task.shape_logit.grad != 0


@pytest.mark.parametrize("label", [0.3, 0.8])
def test_single_class_batch(label):
    _, objective = build_task("regression")
    values = torch.ones(2, requires_grad=True)
    parts = dict(extreme_logit=values, ordinary_magnitude=values + 4, extreme_magnitude=values + 6.5)
    loss = objective(parts, torch.full((2,), label))
    loss.backward()
    assert loss.isfinite() and values.grad.isfinite().all()

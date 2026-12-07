import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from src.data.preparation_modules.joint_forecast import prepare_joint_data
from src.models.builders import ModelBuilder
from src.train.joint_forecast_train_step import JointForecastLoss, _predict


@pytest.mark.parametrize("lookback", [8, 7])
def test_branch_histories_and_masks_at_split_boundaries(tmp_path, lookback):
    times = np.arange(1., 81.)
    magnitudes = 3. + times % 4
    magnitudes[8:19] = 3.
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame(dict(t=times, Magnitude=magnitudes, Latitude=times, Longitude=-times,
                      Depth=4., dt=1.)).to_csv(raw / "events.csv", index=False)
    cfg = OmegaConf.create(dict(
        task_mode="joint", Mc=3., Twindow=4, dt=2, seed=1, batch_size=80, num_workers=0,
        regression_window=dict(Twindow=lookback, Tfore=8, Mf=5., context_len=1),
        forecast_tasks=[dict(Tfore=2, Mf=4.), dict(Tfore=6, Mf=5.)], split_by_time=True,
        split_dates=dict(train_end="1970-01-25", validation_end="1970-02-18", test_end="1970-03-14"),
    ))
    _, *loaders, _ = prepare_joint_data(cfg, tmp_path)
    for loader, left, right in zip(loaders, [0, 24, 48], [24, 48, 72]):
        ds = loader.dataset
        expected_origins = set()
        for col, (history, horizon, minimum) in enumerate([(4, 2, 4.), (4, 6, 5.), (lookback, 8, 5.)]):
            origins, labels = [], []
            for origin in np.arange(times[0] + history, times[-1] - horizon, 2):
                if origin < left or origin + horizon > right:
                    continue
                events = magnitudes[(times >= origin) & (times < origin + horizon) & (magnitudes >= minimum)]
                if col == 2 and not len(events):
                    continue
                origins.append(origin)
                labels.append(float(bool(len(events))) if col < 2 else (events.max() - 3.) / 6.)
            rows = np.flatnonzero(ds.valid_mask[:, col])
            np.testing.assert_array_equal(ds.forecast_origins[rows], origins)
            np.testing.assert_allclose(ds.targets[rows, col], labels)
            expected_origins.update(origins)
            for row, origin in zip(rows, origins):
                sample = ds[row][0]["regression" if col == 2 else "classification"]
                t = times[(times >= origin - history) & (times < origin)]
                np.testing.assert_array_equal(sample[0], t)
                np.testing.assert_allclose(sample[1], 1 + (t - origin) / history)
        np.testing.assert_array_equal(ds.forecast_origins, sorted(expected_origins))
        packed, targets, valid = next(iter(loader))
        np.testing.assert_array_equal(valid, ds.valid_mask)
        np.testing.assert_array_equal(targets, ds.targets)
        torch.testing.assert_close(packed["classification"][0], valid[:, :2].any(1).nonzero().flatten())
        torch.testing.assert_close(packed["regression"][0], valid[:, -1].nonzero().flatten())


def test_shared_encoder_receives_both_gradients_and_controls_match():
    cfg = OmegaConf.load("config/joint_mixer_forecast.yaml")
    cfg.d_model = 8
    cfg.stats = dict(tau_mean=1., tau_min=0., tau_max=1., tau_q025=.1, tau_q05=.2,
                     tau_unfiltered=1., mag_mean=3.5, b_value=1., mag_completeness=3.)
    cfg.mixer_model_config = dict(d_model=8, input_dim=1, n_layer=1, d_intermediate=0,
                                  attn_layer_idx=[0], attn_cfg=dict(layer="MHA", num_heads=2, causal=True))

    def build(mode):
        torch.manual_seed(42)
        cfg.task_mode = mode
        return ModelBuilder.by_name(cfg.model)()(cfg, torch.device("cpu")).eval()

    joint = build("joint")
    criterion = JointForecastLoss(cfg)
    assert criterion.weights == [.2] * 5 + [1.]
    short = torch.ones(2, 4, 6, dtype=torch.float64)
    short[:, :, 0] = torch.arange(1, 5)
    short[:, :, 1] = torch.linspace(.1, .9, 4)
    short[:, :, 2] = torch.arange(3, 7)
    long = short[:1, :3] * 1.5
    batch = {"classification": (torch.tensor([0, 1]), short), "regression": (torch.tensor([1]), long)}
    y = torch.ones(2, 6)
    pred = _predict(joint, batch, y, "cpu")
    assert pred[0, -1].item() == 0
    losses = criterion(pred, y)
    params = tuple(joint.base_model.encoder.parameters())
    for loss in (losses[:, :-1].mean(), losses[1, -1]):
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        assert any(g is not None and g.abs().sum() > 0 for g in grads)
    for branch, x, expected in [("classification", short, pred[:, :-1]), ("regression", long, pred[1:, -1:])]:
        control = build(branch)
        assert list(control.heads) == [branch]
        for name, param in control.state_dict().items():
            torch.testing.assert_close(param, joint.state_dict()[name])
        torch.testing.assert_close(control(**{branch: x})[branch], expected)

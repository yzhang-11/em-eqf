import numpy as np
import pytest

from src.data.normalization import (
    inverse_normalize_magnitude_range,
    normalize_magnitude_range,
    resolve_magnitude_bounds,
    validate_magnitude_bounds,
)


class _Args:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


def test_validate_magnitude_bounds_ok():
    mag_min, mag_max = validate_magnitude_bounds(3.0, 9.0)
    assert np.isclose(mag_min, 3.0)
    assert np.isclose(mag_max, 9.0)


def test_validate_magnitude_bounds_invalid_order():
    with pytest.raises(ValueError):
        validate_magnitude_bounds(9.0, 3.0)


def test_normalize_and_inverse_magnitude_range_roundtrip():
    values = np.array([3.0, 4.5, 6.0, 9.0], dtype=float)
    norm = normalize_magnitude_range(values, mag_min=3.0, mag_max=9.0)
    back = inverse_normalize_magnitude_range(norm, mag_min=3.0, mag_max=9.0)
    assert np.allclose(back, values, atol=1e-8)


def test_resolve_magnitude_bounds_defaults():
    args = _Args()
    mag_min, mag_max = resolve_magnitude_bounds(args)
    assert np.isclose(mag_min, 3.0)
    assert np.isclose(mag_max, 9.0)


@pytest.fixture
def event_dataset():
    import pandas as pd
    from src.data.event_loader import EventDataset, construct_samples_list

    origins = [10., 20., 30.]
    df = pd.DataFrame(dict(t=[np.nextafter(5., 0.), 5., 10., 15., 20., 29., 30.],
                           Magnitude=[8., 4., 6., 3.4, 5., 3.1, 9.],
                           Latitude=0., Longitude=0., Depth=1., dt=0.))
    _, arrays = construct_samples_list(df, df, Mc=3, Mf=4, Twindow=9, Tfore=5, t_array=origins)

    def dataset():
        return EventDataset(arrays, Mf=4, task_type='regression', forecast_origins=origins)

    return dataset


def test_persistence_residual_uses_training_stats_and_decodes_by_window(event_dataset):
    data = event_dataset()
    stats = data.use_persistence_residual([0, 1], horizon=5, lookback=9)
    assert stats == pytest.approx(dict(mean=.75, scale=1.25, fallback=5.5))
    z, past = np.array(data.labels).T
    np.testing.assert_allclose(z[:2], [1., -1.])
    np.testing.assert_allclose(past, [4., 5.5, 5.5])
    np.testing.assert_allclose(data.inverse_normalize_label(z[::-1], past[::-1]), [9., 5., 6.])

    restored = event_dataset()
    restored.use_persistence_residual([], 5, 9, stats=stats)
    np.testing.assert_array_equal(restored.labels, data.labels)
    assert event_dataset().use_persistence_residual([0], 5, 9)["scale"] == 1.


def test_collect_predictions_restores_window_order_after_shuffling(event_dataset):
    import torch
    from src.data.event_loader import collate_fn
    from src.data.sampling import EpochShuffleSampler
    from src.train.regressor_train_step import collect_predictions

    class MagnitudeModel(torch.nn.Module):
        def forward(self, x):
            return x[:, :, 2].sum(dim=1)

    dataset = event_dataset()
    sampler = EpochShuffleSampler(dataset, seed=0)
    assert list(sampler) != list(range(len(dataset)))
    kwargs = dict(batch_size=2, collate_fn=collate_fn)
    ordered = torch.utils.data.DataLoader(dataset, **kwargs)
    shuffled = torch.utils.data.DataLoader(dataset, sampler=sampler, **kwargs)
    model = MagnitudeModel()
    expected = collect_predictions(ordered, model, "cpu")
    actual = collect_predictions(shuffled, model, "cpu")
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("weight", [0., .1, 1.])
def test_blend_uses_physical_peak_and_falls_back_to_direct(event_dataset, weight, tmp_path, monkeypatch):
    import torch
    from src.data.event_loader import collate_fn
    from src.train import regressor_train_step as step

    class ConstantDirect(torch.nn.Module):
        def forward(self, x):
            return x.new_full((len(x),), .5)  # 6 magnitude units

    data = event_dataset()
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(data, [2, 0, 1]), batch_size=2, collate_fn=collate_fn)
    monkeypatch.setattr(step, "plot_regression_scatter", lambda *args, **kwargs: None)
    monkeypatch.setattr(step, "plot_regression_series", lambda *args, **kwargs: None)
    scores = step.evaluate_persistence_blend(ConstantDirect(), loader, loader, loader, "cpu", tmp_path, 5, 9, weight)
    with np.load(tmp_path / "predictions_test.npz") as predictions:
        expected = [6., 6. - 2. * weight, 6.]
        np.testing.assert_allclose(predictions["persistence_maximum"], [np.nan, 4., np.nan])
        np.testing.assert_allclose(predictions["prediction"], expected)
        assert scores["MAE"] == pytest.approx(np.abs(np.array(expected) - [9., 6., 5.]).mean())

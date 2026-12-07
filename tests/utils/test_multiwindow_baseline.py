import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from src.utils import multiwindow_baseline as baseline


def test_select_window_by_name_then_apply_its_mask(tmp_path):
    cfg = OmegaConf.create(dict(seed=1, Mc=3., forecast_tasks=[dict(Tfore=10, Mf=4.), dict(Tfore=20, Mf=5.)]))
    np.savez(tmp_path / "predictions_test_best_1.npz",
             origin_day=[10., 20., 30.], task_names=["tf_20_mf_5p0", "tf_10_mf_4p0"],
             target=[[0, 1], [1, 0], [0, 0]], score=[[.1, .8], [.6, .2], [np.nan, .4]],
             valid_mask=[[True, True], [True, True], [False, True]], threshold=[.55, .4],
             regression_prediction=[5., 5., 5.])
    frame = baseline.read_best_predictions(tmp_path, cfg)
    short = frame.loc[frame.Tfore == 10]
    long = frame.loc[frame.Tfore == 20]
    np.testing.assert_array_equal(short.origin_day, [10., 20., 30.])
    np.testing.assert_array_equal(short.score, [.8, .2, .4])
    np.testing.assert_array_equal(long.origin_day, [10., 20.])
    np.testing.assert_array_equal(long.target, [0, 1])
    assert long.Mf.eq(5.).all() and long.threshold.eq(.55).all()


def test_shifted_forecast_origins_cannot_be_paired_even_if_labels_match(monkeypatch):
    features = pd.DataFrame()
    features.attrs["split_origins"] = {"test": [10., 20.]}
    monkeypatch.setattr(baseline, "prepare_data_rf", lambda cfg, path: (
        None, features, None, None, None, None, None, np.array([1, 0])))
    samples = pd.DataFrame(dict(Tfore=10, Mf=4., seed=1, origin_day=[20., 30.], target=[1, 0],
                                score=[.8, .2], threshold=.5))
    with pytest.raises(ValueError, match="origins or labels differ"):
        baseline.evaluate_rf_windows(samples, OmegaConf.create({}), ".")

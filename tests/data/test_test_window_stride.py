from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.data.preparation_modules.core import _make_test_dataset_with_stride


def _args(task_type):
    return SimpleNamespace(
        test_dt=20,
        dt=5,
        split_dates={
            "train_end": "1970-01-21",
            "validation_end": "1970-02-10",
            "test_end": "1970-04-11",
        },
        Mc=3,
        Mf=4,
        Twindow=10,
        Tfore=5,
        context_len=0,
        task_type=task_type,
    )


def _catalog():
    t = np.arange(0., 120.)
    return pd.DataFrame({
        "t": t,
        "Magnitude": np.full_like(t, 5.),
        "Latitude": np.linspace(0., 1., len(t)),
        "Longitude": np.linspace(1., 2., len(t)),
        "Depth": np.linspace(2., 3., len(t)),
        "dt": np.ones_like(t),
    })


def test_test_stride_resamples_only_requested_forecast_origins():
    args = _args("regression")
    test_set = _make_test_dataset_with_stride(args, _catalog(), task_type="regression", fit_end=20.)
    origins = test_set.forecast_origins

    np.testing.assert_array_equal(origins, [40., 60., 80.])
    assert np.all(np.diff(origins) == args.test_dt)


def test_test_stride_builds_classification_labels_on_new_origins():
    args = _args("classification")
    test_set = _make_test_dataset_with_stride(args, _catalog(), task_type="classification", fit_end=20.)

    assert len(test_set) == 3
    assert set(test_set.labels) == {1}

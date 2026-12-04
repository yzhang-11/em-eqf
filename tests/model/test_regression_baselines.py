from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.data.event_loader import HISTORY_ARRAY_FIELDS, collate_fn
from src.models.regression_baselines import RegressionBaselines


def test_outputs_share_training_statistics_and_exact_window_boundary():
    args = SimpleNamespace(Twindow=360, Tfore=180, Mf=4, mag_min=3, mag_max=9)
    model = RegressionBaselines(args)
    model.fit([0., .2, .4, 1.], latest_target_end=1234.)
    rows = np.zeros((3, len(HISTORY_ARRAY_FIELDS)), dtype=np.float64)
    rows[:, HISTORY_ARRAY_FIELDS.index('t_nl')] = [np.nextafter(.5, 0.), .5, .75]
    rows[:, HISTORY_ARRAY_FIELDS.index('Magnitude')] = [8., 6., 3.5]
    x, _ = collate_fn([(rows.T, 0.), (rows[:0].T, 0.)], dtype=torch.float64)
    expected = torch.tensor([[.4, .3, 5/6, .5], [.4, .3, .3, .3]], dtype=torch.float64)
    torch.testing.assert_close(model(x), expected)
    for i, method in enumerate(model.names):
        args.baseline_method = method
        single = RegressionBaselines(args)
        single.load_state_dict(model.state_dict())
        torch.testing.assert_close(single(x), expected[:, i])
    torch.testing.assert_close(model(x[:, :0]), expected[[1, 1]])


def test_persistence_requires_the_full_previous_horizon():
    args = SimpleNamespace(Twindow=90, Tfore=180, Mf=3, baseline_method='all')
    with pytest.raises(ValueError, match='Tfore'):
        RegressionBaselines(args)

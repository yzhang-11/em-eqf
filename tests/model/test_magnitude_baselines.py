import math
from types import SimpleNamespace

import pytest
import torch

from src.data import Batch, Sequence
from src.distributions import GutenbergRichter
from src.models.tpp.magnitude_baselines import MagnitudeBaselines, select_magnitude_parameters


def test_magnitude_baselines_use_only_prior_events_and_score_only_nll_mask():
    seq = Sequence(
        inter_times=torch.tensor([1.0, 1.0, 3.0, 1.0]),
        mag=torch.tensor([3.0, 4.0, 5.0]),
        t_nll_start=1.5,
    )
    short = Sequence(inter_times=torch.tensor([1.0, 1.0]), mag=torch.tensor([3.0]))
    batch = Batch.from_list([seq, short])
    model = MagnitudeBaselines(
        SimpleNamespace(mag_completeness=2.0, b_window_len=1.0, b_min_count=1, b_delta=1.0, b_a0=2.0)
    )
    model.fit([batch])

    predictions = model.predict_b(batch)
    torch.testing.assert_close(
        predictions["sliding_window"][0, :3], torch.tensor([1.0, 1.0 / math.log(10.0), 1.0])
    )
    torch.testing.assert_close(
        predictions["bayesian"][0, :3],
        torch.tensor([1.0, 3.0 / (2.0 + math.log(10.0)), 4.0 / (2.0 + 3.0 * math.log(10.0))]),
    )
    for name, b in predictions.items():
        expected = -GutenbergRichter(b[0, 1:3], mag_min=2.0).log_prob(batch.mag[0, 1:3]).mean()
        out = model.nll_loss(batch, reduction="per_event")[f"{name}_mag"]
        torch.testing.assert_close(out[0], expected)

    batch.mag[0, 2] = 8.0
    for name, b in model.predict_b(batch).items():
        torch.testing.assert_close(b, predictions[name])

    batch.mag[0, 2] = 11.0
    with pytest.raises(ValueError, match="Scored magnitudes"):
        model.nll_loss(batch)


def test_training_constant_fits_scored_training_events_only():
    train = Batch.from_list([Sequence(
        inter_times=torch.tensor([1.0, 1.0, 1.0, 1.0]),
        mag=torch.tensor([8.0, 3.0, 5.0]),
        t_nll_start=1.5,
    )])
    test = Batch.from_list([Sequence(
        inter_times=torch.tensor([1.0, 1.0]), mag=torch.tensor([7.0])
    )])
    model = MagnitudeBaselines(SimpleNamespace(mag_completeness=2.0, baseline_method="training_constant"))
    model.fit([train])
    expected_b = 1.0 / (2.0 * math.log(10.0))
    assert model.training_b == pytest.approx(expected_b)
    torch.testing.assert_close(
        model.predict_b(test)["training_constant"], torch.full_like(test.mag, expected_b)
    )
    expected_nll = -GutenbergRichter(expected_b, mag_min=2.0).log_likelihood(test.mag, test.nll_event_mask)
    torch.testing.assert_close(model.nll_loss(test, reduction="per_event")["training_constant_mag"], expected_nll)


def test_event_window_uses_last_eligible_events_and_excludes_current_mark():
    model = MagnitudeBaselines(SimpleNamespace(
        mag_completeness=2., baseline_method="sliding_window", b_window_mode="event_count",
        b_window_count=2, b_min_count=2, b_prior=1.3,
    ))
    mags = torch.tensor([2., 2., 1., 4., 5., 6.], dtype=torch.double)
    times = torch.tensor([1., 2., 3., 100., 100., 200.], dtype=torch.double)
    counts, sums = model.window_statistics(mags, times)
    assert counts.tolist() == [0, 1, 2, 2, 2, 2]
    assert sums.tolist() == [0, 0, 0, 0, 2, 5]
    pred = model._window_b(mags, times)
    assert pred.tolist() == pytest.approx([1.3]*4 + [1/math.log(10), 0.4/math.log(10)])
    mags[-1] = 8.
    torch.testing.assert_close(model._window_b(mags, times), pred)


def test_validation_selection_and_both_normalizations():
    args = SimpleNamespace(
        mag_completeness=2., b_select_on_validation=True, b_window_mode="event_count",
        b_window_count=3, b_min_count=1, b_window_count_grid=[2, 1],
        b_delta_grid=[0.99, 0.5], b_delta=0.98,
    )
    batch = Batch.from_list([Sequence(
        inter_times=torch.tensor([1., 1., 1., 2.]),
        mag=torch.tensor([5., 2.5, 2.5]), t_nll_start=2.5,
    )])
    grid = select_magnitude_parameters(args, [batch])
    assert args.b_window_count == 1
    assert args.b_delta == min(grid["b_delta"], key=grid["b_delta"].get)
    model = MagnitudeBaselines(args)
    model.fit([batch])
    out = model.nll_loss(batch, report_both=True)
    for key, name in (("b_window_count", "sliding_window"), ("b_delta", "bayesian")):
        nll = out[f"{name}_mag_per_event"].item()
        assert nll == pytest.approx(min(grid[key].values()))
        assert out[f"{name}_mag_per_time"].item() == pytest.approx(nll / 2.5)
    args.b_select_on_validation = False
    assert select_magnitude_parameters(args, None) == {}


def test_window_configuration_and_empty_validation():
    args = SimpleNamespace(mag_completeness=2., b_window_mode="event_count",
                           b_window_count=10, b_min_count=20)
    with pytest.raises(ValueError, match="b_min_count"):
        MagnitudeBaselines(args)
    args.b_window_mode = "time"
    args.b_select_on_validation = True
    args.b_window_len_grid = [30]
    args.baseline_method = "sliding_window"
    with pytest.raises(ValueError, match="scored events"):
        select_magnitude_parameters(args, [])

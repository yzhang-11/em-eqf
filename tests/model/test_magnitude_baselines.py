import math
from types import SimpleNamespace

import pytest
import torch

from src.data import Batch, Sequence
from src.distributions import GutenbergRichter
from src.models.tpp.magnitude_baselines import MagnitudeBaselines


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

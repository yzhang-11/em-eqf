import pytest
import torch
from torch.distributions import Categorical

from src.distributions import MixtureSameFamily, Weibull


@pytest.mark.parametrize("rate, shape, age", [(1.0, 1.0, 120.0), (0.5, 2.0, 16.0)])
def test_weibull_conditional_excess_hazard_is_exponential(rate, shape, age):
    torch.manual_seed(19)
    component = Weibull(torch.tensor([rate]), torch.tensor([shape]))
    mixture = MixtureSameFamily(Categorical(logits=torch.zeros(1)), component)
    sample = mixture.sample_conditional(torch.tensor(age), (128, 128))

    assert sample.dtype == torch.float32
    assert sample.shape == (128, 128)
    assert torch.isfinite(sample).all() and (sample >= age).all()
    excess_hazard = rate * (sample.double().pow(shape) - age**shape)
    assert excess_hazard.mean().item() == pytest.approx(1.0, abs=0.035)
    assert (excess_hazard > 1).double().mean().item() == pytest.approx(0.36788, abs=0.015)


def test_mixture_draws_components_from_conditional_weights(monkeypatch):
    # Label draws by component to measure the posterior independently of its sampler.
    rates = torch.tensor([[1.0, 1.02], [1.0, 1.02], [1.0, 0.5], [2.0, 1.0]])
    shapes = torch.tensor([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [100.0, 100.0]])
    component = Weibull(rates, shapes)
    prior = Categorical(
        probs=torch.tensor([[0.5, 0.5], [0.25, 0.75], [1.0, 0.0], [0.5, 0.5]])
    )
    mixture = MixtureSameFamily(prior, component)
    ages = torch.tensor([120.0, 0.0, 120.0, 10000.0])
    labels = torch.tensor([0.0, 1.0]).expand_as(rates)

    def draw_labels(lower_bound, sample_shape):
        return labels.expand(*sample_shape, *rates.shape)

    monkeypatch.setattr(component, "sample_conditional", draw_labels)
    torch.manual_seed(31)
    samples = mixture.sample_conditional(ages, (20_000,))
    # Last row has hazards beyond float64 range, but the slower component wins.
    expected = torch.tensor([0.9168273, 0.25, 1.0, 0.0])
    assert samples.shape == (20_000, 4)
    torch.testing.assert_close((samples == 0).float().mean(0), expected, atol=0.015, rtol=0)
    assert (samples[:, 2] == 0).all() and (samples[:, 3] == 1).all()

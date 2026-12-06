import math

import pytest
import torch
from torch.distributions import Categorical

from src.distributions import MixtureSameFamily, Weibull


@pytest.mark.parametrize("tail_rate", [0.01, 1.0])
def test_mixture_tail_has_finite_likelihood_gradients(tail_rate):
    # 24**28 overflows float32. With a small rate the hazard still fits.
    rates = torch.tensor([0.5, tail_rate], requires_grad=True)
    shapes = torch.tensor([1.0, 28.0], requires_grad=True)
    logits = torch.zeros(2, requires_grad=True)
    x = torch.tensor(24.0, requires_grad=True)
    components = Weibull(rates, shapes)
    expected_survival = (-rates.double() * x.double().pow(shapes.double())).float()
    torch.testing.assert_close(components.log_survival(x), expected_survival, rtol=1e-5, atol=0)

    mixture = MixtureSameFamily(Categorical(logits=logits), components)
    log_prob = mixture.log_prob(x)
    assert log_prob.item() == pytest.approx(-12.0 + 2 * math.log(0.5))
    gradients = torch.autograd.grad(log_prob, (rates, shapes, logits, x))
    assert all(grad.isfinite().all() for grad in gradients)
    assert gradients[0][1] == gradients[1][1] == 0

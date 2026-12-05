import pytest
import torch

from src.models.extractors import RepresentationExtractor
from src.models.extractors.mean_pooling import MeanPoolingExtractor


@pytest.mark.parametrize("mask_has_feature_dim", [False, True])
def test_mean_pooling_averages_only_valid_positions(mask_has_feature_dim):
    enc_out = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0], [100.0, 200.0]],
            [[2.0, 4.0], [6.0, 8.0], [10.0, 12.0]],
        ]
    )
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    if mask_has_feature_dim:
        mask = mask.unsqueeze(-1)

    actual = MeanPoolingExtractor()(enc_out, mask)

    expected = torch.tensor([[2.0, 3.0], [6.0, 8.0]])
    torch.testing.assert_close(actual, expected)


def test_mean_pooling_returns_zero_for_fully_padded_sequence():
    enc_out = torch.randn(2, 3, 4, requires_grad=True)
    mask = torch.tensor([[0, 0, 0], [1, 0, 0]])

    actual = MeanPoolingExtractor()(enc_out, mask)

    torch.testing.assert_close(actual[0], torch.zeros(4))
    torch.testing.assert_close(actual[1], enc_out[1, 0])
    assert torch.isfinite(actual).all()
    actual.sum().backward()
    assert enc_out.grad is not None


@pytest.mark.parametrize("name", ["mean", "avg"])
def test_mean_pooling_is_registered(name):
    assert isinstance(RepresentationExtractor.by_name(name)(), MeanPoolingExtractor)

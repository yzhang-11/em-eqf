import pytest
import torch

from src.train.config_setup import _build_classification_criterion


def test_bce_scalar_pos_weight_is_materialized_on_target_device():
    criterion, name, resolved = _build_classification_criterion(
        "bce",
        {"pos_weight": 0.631},
        torch.device("cpu"),
    )

    assert name == "bce"
    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.pos_weight.device.type == "cpu"
    assert criterion.pos_weight.item() == pytest.approx(0.631)
    assert torch.is_tensor(resolved["pos_weight"])


def test_unknown_classification_criterion_is_rejected():
    with pytest.raises(ValueError, match="Unsupported criterion_name"):
        _build_classification_criterion("unknown", {}, torch.device("cpu"))

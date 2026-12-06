from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from src.models.builders import ModelBuilder
from src.train.model_routing import get_train_step_module


@pytest.fixture
def config():
    path = Path(__file__).resolve().parents[2] / "config/reg_cnn_attnpl_t.yaml"
    args = OmegaConf.load(path)
    args.stats = dict(tau_mean=1., tau_min=0., tau_max=2., tau_q025=.1, tau_q05=.2,
                      tau_unfiltered=1., mag_mean=3.5, b_value=1., mag_completeness=3.)
    return args


def test_default_config_predicts_per_window_and_backpropagates(config):
    assert get_train_step_module(config.model) == "regressor_train_step"
    model = ModelBuilder.by_name(config.model)()(config, torch.device("cpu")).eval()
    x = torch.ones(3, 5, 7)
    x[:, :, 0] = torch.arange(1, 6)
    x[:, :, 1] = torch.linspace(.1, .9, 5)
    x[:, :, 2] = torch.linspace(3., 4., 5)
    x[1, 1:] = 0
    x[2] = 0

    prediction = model(x)
    assert prediction.shape == (3,) and torch.isfinite(prediction).all()
    torch.testing.assert_close(prediction[1:2], model(x[1:2, :1]))
    torch.testing.assert_close(prediction[2:], model(x[2:, :0]))
    torch.nn.functional.smooth_l1_loss(prediction, torch.zeros_like(prediction)).backward()
    for conv in model.base_model.encoder.layers:
        assert conv.weight.grad.isfinite().all() and conv.weight.grad.abs().sum() > 0


def test_cnn_preserves_prefix_and_masks_padding_with_multiple_features(config):
    config.features_input_keys = ["loc", "log_inter_times", "mag"]
    config.cnn_config.kernel_sizes = [4, 2]
    model = ModelBuilder.by_name(config.model)()(config, torch.device("cpu")).eval()
    x = torch.ones(2, 7, 7)
    x[:, :, 0] = torch.arange(1, 8)
    x[:, :, 1] = torch.linspace(.1, .9, 7)
    x[:, :, 2] = torch.linspace(3., 4., 7)
    x[1, 3:] = 0

    encoded, mask, _ = model.base_model(x, None)
    prefix, _, _ = model.base_model(x[:, :3], None)
    assert encoded.shape == (2, 7, config.d_model)
    torch.testing.assert_close(encoded[:, :3], prefix)
    assert mask[1, 3:].count_nonzero() == encoded[1, 3:].count_nonzero() == 0

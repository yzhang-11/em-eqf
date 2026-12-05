import pytest
import torch
from omegaconf import OmegaConf

from src.models.builders import ModelBuilder


def build_model(task, num_tokens, attention_layer, causal):
    args = OmegaConf.create(dict(
        d_model=8, mlp_out=1, mlp_hdw=[8], mlp_dropout=0., Twindow=1.,
        stats=dict(tau_mean=1., tau_min=0., tau_max=1., tau_q025=.1, tau_q05=.2,
                   tau_unfiltered=1., mag_mean=3.5, b_value=1., mag_completeness=3.),
        extractor_name="cls_token", extractor_cfg=dict(num_tokens=num_tokens),
        mixer_model_config=dict(d_model=8, input_dim=1, n_layer=1, d_intermediate=0,
                                attn_layer_idx=[0], attn_cfg=dict(layer=attention_layer, num_heads=2, causal=causal)),
    ))
    return ModelBuilder.by_name(task)()(args, torch.device("cpu")).eval()


@pytest.mark.parametrize("task,num_tokens", [("reg_mixer_attnpl_t", 1), ("clf_mixer_attnpl_t", 3)])
@pytest.mark.parametrize("attention_layer,causal", [("MHA", True), ("MHA", False), ("MHATime", False)])
def test_cls_readout_matches_separate_unpadded_windows(task, num_tokens, attention_layer, causal):
    torch.manual_seed(17)
    model = build_model(task, num_tokens, attention_layer, causal)
    x = torch.ones(2, 5, 6, dtype=torch.float64)
    x[:, :, 0] = torch.arange(1, 6)
    x[:, :, 1] = torch.linspace(0.1, 0.9, 5, dtype=x.dtype)
    x[:, :, 2] = torch.arange(3, 8)
    x[0, 2:] = 0
    x.requires_grad_()

    captured = {}
    handle = model.base_model.encoder.register_forward_pre_hook(
        lambda module, args, kwargs: captured.update(kwargs), with_kwargs=True)
    states, valid, _ = model.base_model(x)
    handle.remove()
    assert states.shape == (2, num_tokens, 8) and valid.bool().all()
    assert captured["times"].dtype == torch.float64
    for row, length in enumerate([2, 5]):
        suffix = slice(length, length + num_tokens)
        torch.testing.assert_close(captured["inputs_embeds"][row, suffix], model.base_model.cls_tokens)
        torch.testing.assert_close(captured["times"][row, suffix], x[row, length - 1, 1].expand(num_tokens))
        assert captured["inter_times"][row, suffix].count_nonzero() == 0
        assert captured["non_pad_mask"][row].sum() == length + num_tokens
        torch.testing.assert_close(model.get_pooled_representation(x[row:row+1, :length])[0],
                                   states[row].mean(0))
    torch.testing.assert_close(model(x), model.head(states.mean(1)).squeeze(1))
    model(x).sum().backward()
    assert (model.base_model.cls_tokens.grad.norm(dim=1) > 0).all()
    assert x.grad[0, 0, 2].abs() > 0 and x.grad[0, 2:].count_nonzero() == 0

    with pytest.raises(ValueError, match="full window"):
        model(x, caches=object())

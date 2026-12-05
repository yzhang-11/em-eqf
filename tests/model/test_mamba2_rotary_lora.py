import pytest
import torch
from torch import nn
from torch.nn import functional as F

from src.models.layers.lora import LoRALinear
from src.models.mamba.mamba2_rotary import Mamba2Rotary


def test_lora_linear_preserves_base_and_round_trips_trained_update():
    torch.manual_seed(41)
    base = nn.Linear(8, 6)
    layer = LoRALinear(8, 6, rank=2, alpha=6)
    result = layer.load_state_dict(base.state_dict(), strict=False)
    assert set(result.missing_keys) == {"lora_A", "lora_B"}
    assert not result.unexpected_keys
    x = torch.randn(3, 4, 8)
    torch.testing.assert_close(layer(x), base(x), rtol=0, atol=0)

    optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
    for step in range(2):
        optimizer.zero_grad()
        layer(x).square().mean().backward()
        assert layer.weight.grad is None and layer.bias.grad is None
        assert layer.lora_B.grad.abs().sum() > 0
        if step == 1:
            assert layer.lora_A.grad.abs().sum() > 0
        optimizer.step()
    torch.testing.assert_close(layer.weight, base.weight, rtol=0, atol=0)
    torch.testing.assert_close(layer.bias, base.bias, rtol=0, atol=0)
    expected = F.linear(x, base.weight + 3 * (layer.lora_B @ layer.lora_A), base.bias)
    torch.testing.assert_close(layer(x), expected)
    restored = LoRALinear(8, 6, rank=2, alpha=6)
    restored.load_state_dict(layer.state_dict(), strict=True)
    torch.testing.assert_close(restored(x), layer(x), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Mamba scan requires CUDA")
def test_rotary_scan_uses_both_lora_projections():
    settings = dict(d_model=64, d_state=64, headdim=32, use_conv=False, device="cuda")
    base = Mamba2Rotary(**settings).eval()
    adapted = Mamba2Rotary(**settings, lora=dict(rank=4, alpha=8)).eval()
    result = adapted.load_state_dict(base.state_dict(), strict=False)
    adapters = {f"{proj}.lora_{matrix}" for proj in ("in_proj", "out_proj") for matrix in ("A", "B")}
    assert set(result.missing_keys) == adapters
    assert not result.unexpected_keys
    for name, param in adapted.named_parameters():
        param.requires_grad_(name in adapters)
    x = torch.randn(2, 32, 64, device="cuda")
    times = torch.arange(32, device="cuda").expand(2, -1)
    output = adapted(x, times=times)
    torch.testing.assert_close(output, base(x, times=times), rtol=0, atol=0)
    output.square().mean().backward()
    for proj in (adapted.in_proj, adapted.out_proj):
        assert proj.lora_B.grad.abs().sum() > 0

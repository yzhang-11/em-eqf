"""Low-rank adaptation for dense projections."""

import math

from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Linear):
    """Keep the frozen Linear checkpoint keys and learn an additive low-rank update."""

    def __init__(self, in_features, out_features, *, rank: int, alpha: float, **kwargs):
        if type(rank) is not int or not 0 < rank <= min(in_features, out_features):
            raise ValueError("LoRA rank must be a positive integer within the projection dimensions")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("LoRA alpha must be finite and positive")
        super().__init__(in_features, out_features, **kwargs)
        self.requires_grad_(False)
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(self.weight.new_empty(rank, in_features))
        self.lora_B = nn.Parameter(self.weight.new_zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, input):
        update = F.linear(F.linear(input, self.lora_A), self.lora_B)
        return super().forward(input) + self.scaling * update

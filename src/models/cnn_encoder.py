from torch import nn
from torch.nn import functional as F


class CNNEncoder(nn.Module):
    """Causal convolutions over events, preserving one state per input event."""

    def __init__(self, input_dim, d_model, kernel_sizes, dropout):
        super().__init__()
        if not kernel_sizes or any(type(k) is not int or k < 1 for k in kernel_sizes):
            raise ValueError("kernel_sizes must contain positive integers")
        self.layers = nn.ModuleList()
        for kernel_size in kernel_sizes:
            self.layers.append(nn.Conv1d(input_dim, d_model, kernel_size))
            input_dim = d_model
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs, caches=None):
        mask = inputs["non_pad_mask"]
        channel_mask = mask.transpose(1, 2)
        x = inputs["features"].transpose(1, 2)
        for conv in self.layers:
            x = conv(F.pad(x, (conv.kernel_size[0] - 1, 0)))
            x = self.dropout(F.silu(x)) * channel_mask
        return x.transpose(1, 2), mask, None

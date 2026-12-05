import torch
from torch import nn
from torch.nn import functional as F

from .mixer_seq import MixerModelWrapper


class CLSTokenMixerWrapper(MixerModelWrapper):
    """Encode a full event window and return only its contextualized CLS tokens."""

    def __init__(self, encoder, input_adapter, device, num_tokens=1):
        super().__init__(encoder, input_adapter, device)
        if type(num_tokens) is not int or num_tokens < 1:
            raise ValueError("num_tokens must be a positive integer")
        self.cls_tokens = nn.Parameter(next(encoder.parameters()).new_empty(num_tokens, encoder.d_model))
        nn.init.normal_(self.cls_tokens, std=encoder.initializer_cfg.get("initializer_range", 0.02))

    def forward(self, batch, inference_params=None):
        if inference_params is not None:
            raise ValueError("CLS pooling requires a full window; appending CLS tokens would modify the event cache")

        inputs = self._prepare_inputs(batch)
        embeddings = self.encoder.input_proj(inputs.pop("features"))
        mask = inputs.pop("non_pad_mask")
        num_tokens = self.cls_tokens.size(0)
        # MixerAdapter batches are right-padded. Insert before the padding so
        # causal layers see the same history for a window alone or in a batch.
        lengths = mask.squeeze(-1).long().sum(dim=1, keepdim=True)
        positions = lengths + torch.arange(num_tokens, device=embeddings.device)
        rows = torch.arange(embeddings.size(0), device=embeddings.device)[:, None]
        embeddings = F.pad(embeddings, (0, 0, 0, num_tokens))
        embeddings[rows, positions] = self.cls_tokens.to(embeddings.dtype)
        mask = F.pad(mask, (0, 0, 0, num_tokens))
        mask[rows, positions] = 1

        # A readout token shares the last event's clock and advances no time.
        if "times" in inputs:
            times = inputs["times"]
            last_time = F.pad(times, (1, 0)).gather(1, lengths)
            times = F.pad(times, (0, num_tokens))
            times[rows, positions] = last_time
            inputs["times"] = times
        if "inter_times" in inputs:
            gaps = F.pad(inputs["inter_times"], (0, num_tokens))
            gaps[rows, positions] = 0
            inputs["inter_times"] = gaps

        # Bidirectional attention needs an explicit key mask for trailing pads.
        valid_keys = mask.squeeze(-1)[:, None, None, :].bool()
        encoded = self.encoder(inputs_embeds=embeddings, non_pad_mask=mask, valid_keys=valid_keys, **inputs)
        return encoded[rows, positions], mask[rows, positions], None

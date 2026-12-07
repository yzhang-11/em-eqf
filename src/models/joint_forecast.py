"""Two history windows, separate readouts and one registered pretrained Mixer."""
import torch
from torch import nn
from omegaconf import OmegaConf

from src.models.builders.mixer_readout import build_sequence_pool
from src.models.heads import TaskHead
from src.models.input_adapters import MixerAdapter
from src.models.mamba.mixer_seq import MixerModel, MixerModelWrapper


class JointMixerForecast(nn.Module):
    def __init__(self, args, device):
        super().__init__()
        encoder = MixerModel(**args.mixer_model_config, device=device, dtype=torch.float32)
        adapter = MixerAdapter(args)
        self.base_model = MixerModelWrapper(encoder, adapter, device)
        reg_args = OmegaConf.merge(args, args.regression_window, args.regression_readout)
        self.adapters = {"classification": adapter, "regression": MixerAdapter(reg_args)}
        self.pools = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        # Construct in a fixed order so matched single-task controls start from
        # the same readout weights as the corresponding branch of the joint model.
        for name, cfg, width in (("classification", args, len(args.forecast_tasks)), ("regression", reg_args, 1)):
            pool, dim = build_sequence_pool(cfg, device)
            head = TaskHead(dim, width, hidden_layers=cfg.mlp_hdw, dropout=cfg.mlp_dropout, device=device)
            if args.task_mode in ("joint", name):
                self.pools[name] = pool
                self.heads[name] = head

    def forward(self, *, classification=None, regression=None):
        outputs = {}
        for name, history in (("classification", classification), ("regression", regression)):
            if history is None:
                continue
            adapter = self.adapters[name]
            encoded, mask, _ = self.base_model(history, input_adapter=adapter)
            extras = {key: value.to(encoded) for key, value in adapter.get_extra_inputs(history).items()}
            pooled = self.pools[name](encoded, mask, extras)
            outputs[name] = self.heads[name](pooled)
        return outputs

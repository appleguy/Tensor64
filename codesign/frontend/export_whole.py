"""The whole model, as its public definition computes it, into one torch.export graph."""
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

import frontend as f
import named_ops as n


class Reply(nn.Module):
    """Every position's token goes in; words are scored for the last position only."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, position_ids):
        return self.model(input_ids=input_ids, position_ids=position_ids, use_cache=False, logits_to_keep=1).logits


def export(fields, positions=7):
    """fields: a transformers config as a dict. Weights are made up and never allocated."""
    fields = dict(fields)
    config = AutoConfig.for_model(fields.pop("model_type"), **fields)
    config._attn_implementation = "t64"
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config).eval()
        n.swap_all(model, config)
        ids = torch.zeros((1, positions), dtype=torch.long)
        where = torch.arange(positions)[None]
        with torch.no_grad(), n.rotation_named(model):
            program = torch.export.export(Reply(model), (ids, where), strict=False)
    return config, program

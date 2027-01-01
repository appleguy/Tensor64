"""Public model definition -> torch.export graph with block-quantized matrices kept whole.

Nothing here knows a model's name or size: both come from the input file. Weights are made up.
"""
import json
from pathlib import Path

import torch
from torch import nn
from transformers import AttentionInterface, AutoConfig, AutoModel

HERE = Path(__file__).resolve().parent
GROUP = 32    # Values sharing one scale in the made-up stand-in for a block format.


@torch.library.custom_op("t64::block_matmul", mutates_args=())
def block_matmul(x: torch.Tensor, values: torch.Tensor, scales: torch.Tensor, role: str, fmt: str, choice: int) -> torch.Tensor:
    """One block-quantized matrix, as one operation. The body is its plain decomposition."""
    dense = values.float() * scales.repeat_interleave(GROUP, dim=1)[:, : values.shape[1]]
    return x @ dense.T


@block_matmul.register_fake
def _(x, values, scales, role, fmt, choice):
    return x.new_empty((*x.shape[:-1], values.shape[0]))


@torch.library.custom_op("t64::attend", mutates_args=())
def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scaling: float) -> torch.Tensor:
    """Attention over earlier positions. It owns the history: k and v of this call are appended to it."""
    k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    v = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=q.shape[2] > 1, scale=scaling).transpose(1, 2)


@attend.register_fake
def _(q, k, v, scaling):
    return q.new_empty((q.shape[0], q.shape[2], q.shape[1], q.shape[3]))


@torch.library.custom_op("t64::when_chosen", mutates_args=())
def when_chosen(y: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, item: int) -> torch.Tensor:
    """y times this item's router weight where the router chose it, else zero. The choice is known only at run time."""
    return y * (weights * (ids == item)).sum(-1, keepdim=True)


@when_chosen.register_fake
def _(y, ids, weights, item):
    return torch.empty_like(y)


def attention_through_op(module, query, key, value, attention_mask, scaling=1.0, **kwargs):
    return attend(query, key, value, float(scaling)), None


AttentionInterface.register("t64", attention_through_op)


def made_up(rows, columns):
    return torch.randint(-127, 128, (rows, columns), dtype=torch.int8), torch.rand(rows, (columns + GROUP - 1) // GROUP) / 127


class Blocks(nn.Module):
    def __init__(self, rows, columns, role, fmt, choice=-1):
        super().__init__()
        values, scales = made_up(rows, columns)
        self.register_buffer("values", values)
        self.register_buffer("scales", scales)
        self.role, self.fmt, self.choice = role, fmt, choice

    def forward(self, x):
        return block_matmul(x, self.values, self.scales, self.role, self.fmt, self.choice)


class AllItems(nn.Module):
    """Replaces a stack of weight matrices indexed by a run-time choice.

    The public definition loops over the chosen items with data-dependent indexing, which cannot be
    exported. Here every item is traced and gated. Found by shape, not by name: 3-D parameters that share
    their first size; the one ending in the hidden width is gate+up, the other goes back to it.
    """
    def __init__(self, stack, layer, table, act):
        super().__init__()
        params = dict(stack.named_parameters(recurse=False))
        (expand,) = [p for p in params.values() if p.shape[1] != stack.hidden_dim]
        (back,) = [p for p in params.values() if p.shape[1] == stack.hidden_dim]
        self.items, half = expand.shape[0], expand.shape[1] // 2
        self.act = act
        def part(kind, rows, columns, item):
            entry = table["expert." + kind]
            return Blocks(rows, columns, entry["role"], entry["format"][layer], item)
        self.parts = nn.ModuleList(nn.ModuleList([
            part("gate", half, expand.shape[2], e), part("up", half, expand.shape[2], e),
            part("down", back.shape[1], half, e)]) for e in range(self.items))

    def forward(self, x, ids, weights):
        total = torch.zeros_like(x)
        for e, (gate, up, down) in enumerate(self.parts):
            total = total + when_chosen(down(self.act(gate(x)) * up(x)), ids, weights, e)
        return total


def swap(layer_module, layer, table, choose=True):
    for name, child in list(layer_module.named_modules()):
        parent_name, _, leaf = name.rpartition(".")
        parent = layer_module.get_submodule(parent_name) if name else None
        stacked = [p for p in child.parameters(recurse=False) if p.dim() == 3]
        if name and choose and len(stacked) == 2:
            setattr(parent, leaf, AllItems(child, layer, table, child.act_fn))
        elif name in table and table[name]["format"][layer] != "F32":
            rows, columns = child.weight.shape
            entry = table[name]
            setattr(parent, leaf, Blocks(rows, columns, entry["role"], entry["format"][layer]))


class OneLayer(nn.Module):
    """One block of the public definition, with its own rotation angles, as the console computes a layer."""
    def __init__(self, model, layer):
        super().__init__()
        self.block, self.angles = model.layers[layer], model.rotary_emb

    def forward(self, x, position_ids):
        return self.block(x, position_embeddings=self.angles(x, position_ids), attention_mask=None, position_ids=position_ids)


def build(path, choose=True):
    spec = json.loads(Path(path).read_text())
    torch.manual_seed(0)
    fields = dict(spec["config"])
    config = AutoConfig.for_model(fields.pop("model_type"), **fields)
    config._attn_implementation = "t64"
    model = AutoModel.from_config(config).eval()
    for layer in range(config.num_hidden_layers):
        swap(model.layers[layer], layer, spec["weights"], choose)
    return spec, model


def export_layer(model, layer, positions=1, dynamic=False):
    x = torch.randn(1, positions, model.config.hidden_size)
    position_ids = torch.arange(positions)[None]
    shapes = None
    if dynamic:
        p = torch.export.Dim("positions", min=1, max=64)
        shapes = {"x": {1: p}, "position_ids": {1: p}}
    with torch.no_grad():
        return torch.export.export(OneLayer(model, layer), (x, position_ids), dynamic_shapes=shapes, strict=False)

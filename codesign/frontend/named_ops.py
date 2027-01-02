"""Operations that stay whole in the exported graph, each with its plain body, and the swaps that put them there.

Swaps look at module types, parameter shapes and the library's own hooks. No model name or size is here.
"""
import sys
from contextlib import contextmanager

import torch
from torch import nn
from transformers.activations import ACT2FN

import frontend as f


def _fake(op, fn):
    op.register_fake(fn)


@torch.library.custom_op("t64::norm", mutates_args=())
def norm(x: torch.Tensor, gain: torch.Tensor, epsilon: float) -> torch.Tensor:
    """RMS normalization with a learned gain."""
    wide = x.float()
    return gain * (wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + epsilon)).to(x.dtype)


@torch.library.custom_op("t64::rotate", mutates_args=())
def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotary position rotation; cos and sin broadcast over x."""
    half = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin


@torch.library.custom_op("t64::activate", mutates_args=())
def activate(x: torch.Tensor, kind: str) -> torch.Tensor:
    return ACT2FN[kind](x)


@torch.library.custom_op("t64::table_rows", mutates_args=())
def table_rows(ids: torch.Tensor, values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """One row of a block-quantized table for each id."""
    dense = values.float() * scales.repeat_interleave(f.GROUP, dim=1)[:, : values.shape[1]]
    return dense[ids]


_fake(norm, lambda x, gain, epsilon: torch.empty_like(x))
_fake(rotate, lambda x, cos, sin: torch.empty_like(x))
_fake(activate, lambda x, kind: torch.empty_like(x))
_fake(table_rows, lambda ids, values, scales: scales.new_empty((*ids.shape, values.shape[1])))


class Norm(nn.Module):
    def __init__(self, gain, epsilon):
        super().__init__()
        self.weight, self.epsilon = gain, epsilon

    def forward(self, x):
        return norm(x, self.weight, self.epsilon)


class Activate(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def forward(self, x):
        return activate(x, self.kind)


class Table(nn.Module):
    def __init__(self, rows, columns):
        super().__init__()
        values, scales = f.made_up(rows, columns)
        self.register_buffer("values", values)
        self.register_buffer("scales", scales)

    def forward(self, ids):
        return table_rows(ids, self.values, self.scales)


def swap_all(model, config):
    """Replace norms, activations, tables, matrices and stacked per-item weights by the named operations."""
    for name, child in list(model.named_modules()):
        parent_name, _, leaf = name.rpartition(".")
        if not name:
            continue
        parent = model.get_submodule(parent_name)
        stacked = [p for p in child.parameters(recurse=False) if p.dim() == 3]
        if len(stacked) == 2:
            table = {f"expert.{kind}": {"role": kind, "format": [""] * config.num_hidden_layers} for kind in ("gate", "up", "down")}
            setattr(parent, leaf, f.AllItems(child, 0, table, Activate(config.hidden_act)))
        elif type(child).__name__.endswith("RMSNorm"):
            setattr(parent, leaf, Norm(child.weight, float(getattr(child, "variance_epsilon", getattr(child, "eps", None)))))
        elif isinstance(child, nn.Linear):
            if child.bias is not None:
                raise NotImplementedError(f"{name}: a biased matrix has no block operation yet")
            setattr(parent, leaf, f.Blocks(*child.weight.shape, "", ""))
        elif type(child) is type(ACT2FN[config.hidden_act]):
            setattr(parent, leaf, Activate(config.hidden_act))
        elif isinstance(child, nn.Embedding):
            setattr(parent, leaf, Table(*child.weight.shape))


@contextmanager
def rotation_named(model):
    """The library applies rotation through a module-level function; put the named operation there while tracing."""
    def apply(q, k, cos, sin, unsqueeze_dim=1):
        cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
        return rotate(q, cos, sin), rotate(k, cos, sin)
    modules = {sys.modules[type(m).__module__] for m in model.modules()}
    old = [(m, m.apply_rotary_pos_emb) for m in modules if hasattr(m, "apply_rotary_pos_emb")]
    try:
        for m, _ in old:
            m.apply_rotary_pos_emb = apply
        yield
    finally:
        for m, fn in old:
            m.apply_rotary_pos_emb = fn

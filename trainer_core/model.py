"""The model: `T64CSHybrid` + host-resident Engram v2, built from a model config.

Parameter names match the historical `EngramHost` copies, so checkpoints
(`latest.pt` dense state, `engram.pt` tables, `engram-adam.pt`) load unchanged.
Kernel choices are attached as plain attributes after construction:
  * `pool.forward`      -> the chosen expert dispatch
  * `attn._opt_attention` -> the chosen attention (a hook the model already calls)
  * `engram.lookup`     -> the chosen row lookup
No module is patched at import time.
"""
from __future__ import annotations

import math
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.t64_quality.engram_v2 import (engram_v2_indices, engram_v2_layout,
                                               fake_quant_rows, next_prime)
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid

from .kernels import engram as engram_kernels


class RMS(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)


class EngramHost(nn.Module):
    """Engram v2 with the tables host-resident (or on `engram_device`); rows are
    gathered per micro-batch. Parameter names match EngramV2 so the CDB3
    exporter and every checkpoint written so far still read them."""

    def __init__(self, d_model, vocab, spec, eps=1e-6):
        super().__init__()
        orders, head_counts, rows = engram_v2_layout(spec, vocab)
        self.orders, self.head_counts, self.rows = list(orders), list(head_counts), list(rows)
        self.heads = spec.get("heads", 4)
        self.d_head = int(spec.get("d_head", 64))
        self.exact_bigram = spec.get("exact_bigram", False)
        self.sentinel = vocab
        self.table_bits = int(spec.get("table_bits", 8))
        if self.table_bits not in (4, 8, 16) or self.d_head < 1:
            raise ValueError("invalid Engram row precision or width")
        self.stored_scale = bool(spec.get("stored_scale", False))
        self.seed = int(spec.get("seed", 0))
        self.d_mem = sum(self.head_counts) * self.d_head
        self.tables = nn.ParameterList([
            nn.Parameter(torch.empty(self.rows[o], self.d_head))
            for o, count in enumerate(self.head_counts) for _ in range(count)])
        for t in self.tables:
            nn.init.normal_(t, std=0.02)
        self.k_proj = nn.Linear(self.d_mem, d_model, bias=False)
        self.v_proj = nn.Linear(self.d_mem, d_model, bias=False)
        self.h_norm = RMS(d_model, eps)
        self.k_norm = RMS(d_model, eps)
        nn.init.normal_(self.k_proj.weight, std=0.02)
        nn.init.zeros_(self.v_proj.weight)
        self.scale = 1.0 / math.sqrt(d_model)
        self.doc_bos = None
        self.lookup = engram_kernels.reference  # replaced by the trainer's plan

    @torch.compiler.disable
    def _lookup_rows(self, idx, device):
        """Keep sparse table gradients outside the dense Inductor graphs."""
        return self.lookup(self.tables, idx, device)

    def forward(self, x, input_ids, left_ctx=None, qat=False):
        idx = engram_v2_indices(input_ids, self.orders, self.heads, self.rows, self.sentinel,
                                left_ctx, self.seed, doc_bos=self.doc_bos,
                                exact_bigram=self.exact_bigram)
        mem = self._lookup_rows(idx, x.device)
        if qat and self.table_bits < 16:
            mem = fake_quant_rows(mem, self.table_bits, stored_scale=self.stored_scale)
        k = F.linear(mem, self.k_proj.weight)
        v = F.linear(mem, self.v_proj.weight)
        gate = torch.sigmoid((self.h_norm(x) * self.k_norm(k)).sum(-1, keepdim=True) * self.scale)
        return x + gate * v, gate.mean()


def build_model(arch: dict, *, vocab: int, proxy: bool = False) -> T64CSHybrid:
    import copy
    arch = copy.deepcopy(arch)
    cfg = T64CSConfig(vocab_size=vocab, **arch)
    if not 1 <= cfg.top_k <= cfg.num_experts or cfg.expert_ffn_hidden < 1 or cfg.shared_ffn_hidden < 1:
        raise ValueError("invalid expert count, top-k, or FFN width")
    if proxy:
        spec = cfg.engram_v2
        cfg.engram_v2 = None
        model = T64CSHybrid(cfg)
        cfg.engram_v2 = spec
    else:
        model = T64CSHybrid(cfg)
    model.engram = EngramHost(cfg.d_model, vocab, cfg.engram_v2, cfg.rms_norm_eps)
    model.engram_doc_bos = 0
    model.collect_stats = False
    return model


def move_dense_to(model, device):
    """Move everything except the Engram tables (they have their own device)."""
    tables = model.engram.tables
    model.engram.tables = None
    try:
        model.to(device)
    finally:
        model.engram.tables = tables


def engram_to(model, device):
    for t in model.engram.tables:
        t.data = t.data.to(device)
    engram_kernels.cache_bump()


def dense_state(model) -> dict:
    return {k: v for k, v in model.state_dict().items() if not k.startswith("engram.tables.")}


def load_dense(model, sd: dict) -> None:
    missing, unexpected = model.load_state_dict(sd, strict=False)
    allowed = {f"engram.tables.{i}" for i in range(len(model.engram.tables))}
    if unexpected or set(missing) != allowed:
        raise ValueError(f"incomplete or unexpected dense state: missing={sorted(missing)} "
                         f"unexpected={sorted(unexpected)}")


def _pool_forward(self, x, idx, weights, capacity, qat=False, collect_stats=True, valid=None):
    return self._kc_dispatch(self, x, idx, weights, capacity, qat=qat,
                             collect_stats=collect_stats, valid=valid)


def attach_plan(model, plan: dict) -> dict:
    """Attach the chosen kernel variants to a built model. Returns what was set."""
    attached = {}
    for i, blk in enumerate(model.blocks):
        if getattr(blk, "experts", None) is not None:
            blk.experts._kc_dispatch = plan["expert_dispatch"]["variant"].fn
            blk.experts.forward = types.MethodType(_pool_forward, blk.experts)
        if getattr(blk, "attn", None) is not None and not plan["attention"]["variant"].is_reference:
            blk.attn._opt_attention = plan["attention"]["variant"].fn
    model.engram.lookup = plan["engram_lookup"]["variant"].fn
    for op, entry in plan.items():
        attached[op] = entry["name"]
    return attached

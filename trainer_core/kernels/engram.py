"""Engram v2 row lookup: reference (one embedding per table, gathered on the
table's device) and fast (all tables as one stacked buffer, one embedding).

The tables stay a ParameterList, so checkpoint names, `engram.pt` layout and the
sparse-row Adam contract are unchanged. The fast variant keeps a detached
stacked copy for the gather; the trainer bumps the cache after every table Adam
step and after a resume (`cache_bump`), and the per-table sparse gradients are
built by the custom backward below, never a dense grad over all rows.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..registry import Needs, Variant

OPS = "engram_lookup"

_VERSION = 0
_CACHE: dict = {}


def cache_bump() -> None:
    """Invalidate the stacked copy (call after a table update or a load)."""
    global _VERSION
    _VERSION += 1


def reset_cache() -> None:
    _CACHE.clear()
    cache_bump()


def reference(tables, idx, device):
    """idx: [[ (b, s) per head ] per order]; returns (b, s, sum(d_head))."""
    rows, ti = [], 0
    for per_head in idx:
        for ix in per_head:
            t = tables[ti]
            ti += 1
            r = F.embedding(ix.reshape(-1).to(t.device), t, sparse=True)
            r = r.to(device, non_blocking=True)
            rows.append(r.view(*ix.shape, t.shape[1]))
    if ti != len(tables):
        raise ValueError(f"index/table count mismatch: {ti} vs {len(tables)}")
    return torch.cat(rows, dim=-1)


class _Gather(torch.autograd.Function):
    """Forward reads the cached stacked copy; the tables are passed as graph
    inputs so backward can hand each of them its own sparse COO gradient."""

    @staticmethod
    def forward(ctx, stacked, offsets, shapes, *rest):
        nt = len(shapes)
        tables, ids = rest[:nt], rest[nt:]
        cat = torch.cat([ids[i] + offsets[i] for i in range(nt)])
        ctx.ids, ctx.shapes = ids, shapes
        ctx.save_for_backward(cat)
        return F.embedding(cat, stacked)

    @staticmethod
    def backward(ctx, g):
        grads, lo = [], 0
        for ids, rows in zip(ctx.ids, ctx.shapes):
            m = ids.numel()
            part = g[lo:lo + m]
            lo += m
            grads.append(torch.sparse_coo_tensor(ids.unsqueeze(0), part, size=(rows, g.shape[-1])).coalesce())
        return (None, None, None, *grads, *([None] * len(ctx.shapes)))


def _stacked(tables):
    key = tuple(id(t) for t in tables)
    ent = _CACHE.get("slot")
    sig = (_VERSION, key, tables[0].device, tables[0].dtype)
    if ent is not None and ent[0] == sig:
        return ent[1], ent[2], ent[3]
    stacked = torch.cat([t.detach() for t in tables], 0)
    shapes = [t.shape[0] for t in tables]
    offsets = [0]
    for r in shapes:
        offsets.append(offsets[-1] + r)
    _CACHE["slot"] = (sig, stacked, offsets, shapes)
    return stacked, offsets, shapes


def stacked(tables, idx, device):
    flat = [ix for per_head in idx for ix in per_head]
    if len(flat) != len(tables):
        raise ValueError(f"index/table count mismatch: {len(flat)} vs {len(tables)}")
    buf, offsets, shapes = _stacked(tables)
    ids = [ix.reshape(-1).to(buf.device) for ix in flat]
    mem = _Gather.apply(buf, offsets, shapes, *tables, *ids)
    mem = mem.to(device, non_blocking=True)
    dh = tables[0].shape[1]
    return mem.view(*flat[0].shape, len(flat) * dh)


def register(reg):
    reg.add(Variant(OPS, "reference", reference, Needs(), "one embedding per table"))
    reg.add(Variant(OPS, "stacked", stacked, Needs(device=("cpu", "cuda")),
                    "one embedding over a cached stacked copy; per-table sparse grads"))

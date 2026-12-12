"""Sparse-row Adam for the Engram tables: reference (loop over tables) and
stacked (one select/update over all rows, then one index_add per table).

Both produce the same row updates because a row's update depends only on that
row. The saved state keeps the historical layout -- a list of per-table m and v
bf16 tensors plus `step`/`step_n` -- so `engram-adam.pt` from the old trainers
loads unchanged.
"""
from __future__ import annotations

import math

import torch

from ..registry import Needs, Variant

OPS = "sparse_adam"


class SparseTableAdam:
    """Reference: Adam for sparse row gradients, m and v dense per table."""

    def __init__(self, tables, betas=(0.9, 0.95), eps=1e-8):
        self.tables = list(tables)
        self.m = [torch.zeros_like(t, dtype=torch.float32) for t in self.tables]
        self.v = [torch.zeros_like(t, dtype=torch.float32) for t in self.tables]
        self.b1, self.b2, self.eps = betas[0], betas[1], eps
        self.step_n = 0

    @torch.no_grad()
    def step(self, lr):
        self.step_n += 1
        bc1 = 1.0 - self.b1 ** self.step_n
        bc2 = 1.0 - self.b2 ** self.step_n
        for t, m, v in zip(self.tables, self.m, self.v):
            if t.grad is None:
                continue
            g = t.grad.coalesce()
            ix = g.indices()[0]
            val = g.values().float()
            mi = m.index_select(0, ix)
            vi = v.index_select(0, ix)
            mi.mul_(self.b1).add_(val, alpha=1.0 - self.b1)
            vi.mul_(self.b2).addcmul_(val, val, value=1.0 - self.b2)
            m.index_copy_(0, ix, mi)
            v.index_copy_(0, ix, vi)
            denom = vi.sqrt().div_(math.sqrt(bc2)).add_(self.eps)
            t.data.index_add_(0, ix, mi.div(denom).mul_(-lr / bc1).to(t.dtype))
            t.grad = None

    def state_dict(self, step):
        return dict(step=step, step_n=self.step_n,
                    m=[x.to(torch.bfloat16).cpu() for x in self.m],
                    v=[x.to(torch.bfloat16).cpu() for x in self.v])

    def load_state_dict(self, sd):
        self.step_n = int(sd["step_n"])
        for dst, src in zip(self.m + self.v, sd["m"] + sd["v"]):
            dst.copy_(src)


class StackedSparseAdam(SparseTableAdam):
    """One flat m/v pair and one fused update; per-table writes stay separate."""

    def __init__(self, tables, betas=(0.9, 0.95), eps=1e-8):
        self.tables = list(tables)
        dev = self.tables[0].device
        rows = [t.shape[0] for t in self.tables]
        dh = self.tables[0].shape[1]
        self.offsets = [0]
        for r in rows:
            self.offsets.append(self.offsets[-1] + r)
        self.m = torch.zeros((sum(rows), dh), dtype=torch.float32, device=dev)
        self.v = torch.zeros((sum(rows), dh), dtype=torch.float32, device=dev)
        self.b1, self.b2, self.eps = betas[0], betas[1], eps
        self.step_n = 0

    @torch.no_grad()
    def step(self, lr):
        self.step_n += 1
        bc1 = 1.0 - self.b1 ** self.step_n
        bc2 = 1.0 - self.b2 ** self.step_n
        idx, vals, spans, empty = [], [], [], torch.empty(0, dtype=torch.long, device=self.m.device)
        for t, off in zip(self.tables, self.offsets):
            if t.grad is None:
                idx.append(empty)
                vals.append(torch.empty((0, self.m.shape[1]), dtype=torch.float32, device=self.m.device))
                spans.append(0)
                continue
            g = t.grad.coalesce()
            i = g.indices()[0]
            idx.append(i)
            vals.append(g.values().float())
            spans.append(i.numel())
        if not any(spans):
            return
        ix = torch.cat([i + off for i, off in zip(idx, self.offsets) if i.numel()])
        val = torch.cat([v for v, s in zip(vals, spans) if s > 0])
        mi = self.m.index_select(0, ix)
        vi = self.v.index_select(0, ix)
        mi.mul_(self.b1).add_(val, alpha=1.0 - self.b1)
        vi.mul_(self.b2).addcmul_(val, val, value=1.0 - self.b2)
        self.m.index_copy_(0, ix, mi)
        self.v.index_copy_(0, ix, vi)
        denom = vi.sqrt().div_(math.sqrt(bc2)).add_(self.eps)
        upd = mi.div_(denom).mul_(-lr / bc1)
        lo = 0
        for t, i, s in zip(self.tables, idx, spans):
            if s:
                t.data.index_add_(0, i, upd[lo:lo + s].to(t.dtype))
                lo += s
            t.grad = None

    def state_dict(self, step):
        views = lambda x: [x[a:b].to(torch.bfloat16).cpu()
                           for a, b in zip(self.offsets[:-1], self.offsets[1:])]
        return dict(step=step, step_n=self.step_n, m=views(self.m), v=views(self.v))

    def load_state_dict(self, sd):
        self.step_n = int(sd["step_n"])
        src_m, src_v = sd["m"], sd["v"]
        if isinstance(src_m, torch.Tensor):
            self.m.copy_(src_m.float())
            self.v.copy_(src_v.float())
            return
        for a, b, s in zip(self.offsets[:-1], self.offsets[1:], range(len(src_m))):
            self.m[a:b].copy_(src_m[s].float())
            self.v[a:b].copy_(src_v[s].float())


def make_reference(tables):
    return SparseTableAdam(tables)


def make_stacked(tables):
    return StackedSparseAdam(tables)


def register(reg):
    reg.add(Variant(OPS, "reference", make_reference, Needs(), "per-table loop"))
    reg.add(Variant(OPS, "stacked", make_stacked, Needs(device=("cpu", "cuda")),
                    "flat m/v, fused update, per-table index_add"))

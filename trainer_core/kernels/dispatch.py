"""Expert dispatch: reference (the historical buffer + index_add path) and fast
(the ported `fast` monkeypatch, rewritten to avoid the one unguarded step).

Both implement the same contract as `StreamedExpertPool.forward`:
    (x, idx, weights, capacity, qat, collect_stats, valid) -> (y, dropped)
top-1 of E SwiGLU experts, per-expert capacity, first-come order, dropped
assignments contribute nothing.

The fast path exploits the fact that for top-1 routing the (token -> slot) map
is injective, so both directions -- and both backward passes -- are gathers:

    slot[i] = e_i * cap + pos_i   (pos_i = rank of token i inside its expert)
    inv[s]  = i  such that slot[i] == s, or n for an empty slot

Forward: buf = x[inv] * full, expert GEMMs on the padded (E, cap, d) buffer,
        y = out[slot] * keep * w.
Backward: dx = dy[slot] * keep, dout = dbuf[inv] * full.

Index safety (see tests/test_parity.py::test_plan_bounds and the report for the
Xid 31 analysis): slot is clamped to [0, e*cap-1] before every index_select, and
inv is filled only at kept slots and clamped to [0, n-1] with the `full` mask
zeroing empty slots. Unlike the original monkeypatch, `inv` is written with
`index_copy_` at unique indices only -- no scatter to a shared padding row.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..registry import Needs, Variant

OPS = "expert_dispatch"


# --------------------------------------------------------------------------- reference
def _quant_weights(pool, qat: bool):
    """Same fake-quant choice as the model's forward (q15 goes through `_qat_quantize`)."""
    from experiments.t64_quality.t64cs_hybrid import _fq_stacked
    w_gu, w_dn = pool.w_gate_up, pool.w_down
    if not qat:
        return w_gu, w_dn
    fq = getattr(pool, "_opt_fq_stacked", _fq_stacked)
    if (getattr(pool, "qat_scale", "fp32") == "q15"
            and getattr(pool, "_opt_fq_stacked_scale", None) != "q15"):
        fq = lambda w: _fq_stacked(w, pool._qat_quantize)
    return fq(w_gu), fq(w_dn)


def _positions(flat_e: torch.Tensor, e: int) -> torch.Tensor:
    return (F.one_hot(flat_e, e).cumsum(0) - 1).gather(1, flat_e.unsqueeze(1)).squeeze(1)


def reference(pool, x, idx, weights, capacity, qat=False, collect_stats=True, valid=None):
    n, d = x.shape
    k = idx.shape[1]
    e = pool.num_experts
    flat_e = idx.reshape(-1)
    flat_tok = torch.arange(n, device=x.device).repeat_interleave(k)
    flat_w = weights.reshape(-1)
    flat_valid = valid.repeat_interleave(k) if valid is not None else None
    if flat_valid is not None:
        counts = F.one_hot(flat_e, e) * flat_valid.unsqueeze(1)
        pos = (counts.cumsum(0) - 1).gather(1, flat_e.unsqueeze(1)).squeeze(1)
    else:
        pos = _positions(flat_e, e)
    keep = pos < capacity
    if flat_valid is not None:
        keep = keep & flat_valid
    slot = flat_e * capacity + pos
    buf = x.new_zeros(e * capacity, d)
    buf[slot[keep]] = x[flat_tok[keep]]
    w_gu, w_dn = _quant_weights(pool, qat)
    h = torch.bmm(buf.view(e, capacity, d), w_gu.to(buf.dtype))
    g, u = h.split(pool.hidden, dim=-1)
    out = torch.bmm(F.silu(g) * u, w_dn.to(buf.dtype)).view(e * capacity, d)
    y = x.new_zeros(n, d)
    contrib = out[slot[keep]] * flat_w[keep].unsqueeze(1).to(out.dtype)
    y.index_add_(0, flat_tok[keep], contrib.to(y.dtype))
    dropped = (1.0 - keep[flat_valid].float().mean() if flat_valid is not None
               else 1.0 - keep.float().mean()) if collect_stats else None
    return y, dropped


# --------------------------------------------------------------------------- fast
class _Take(torch.autograd.Function):
    """y = x[a] * ma. Because (slot, inv) are mutually inverse on kept entries,
    dx = dy[b] * mb."""

    @staticmethod
    def forward(ctx, x, a, ma, b, mb):
        ctx.save_for_backward(b, mb)
        return x.index_select(0, a) * ma

    @staticmethod
    def backward(ctx, g):
        b, mb = ctx.saved_tensors
        return g.index_select(0, b) * mb, None, None, None, None


def _plan(flat_e: torch.Tensor, e: int, cap: int, dt: torch.dtype):
    """(slot, keep_mask, inv, full_mask, keep) with unique, in-range indices."""
    n = flat_e.numel()
    cnt = F.one_hot(flat_e, e).to(torch.int32).cumsum(0)
    pos = cnt.gather(1, flat_e.unsqueeze(1)).squeeze(1).long() - 1
    keep = pos < cap
    kept_slot = flat_e[keep].long() * cap + pos[keep]
    inv = torch.full((e * cap,), n, dtype=torch.long, device=flat_e.device)
    inv.index_copy_(0, kept_slot, torch.arange(n, device=flat_e.device)[keep])
    full = inv < n
    slot = torch.where(keep, flat_e.long() * cap + pos, torch.full_like(pos, e * cap - 1))
    slot = slot.clamp_(0, e * cap - 1)
    return slot, keep.unsqueeze(1).to(dt), inv.clamp_max(n - 1), full.unsqueeze(1).to(dt), keep


def fast(pool, x, idx, weights, capacity, qat=False, collect_stats=True, valid=None):
    # top-1 and no padding mask: the plan above; anything else uses the reference.
    if idx.shape[1] != 1 or valid is not None:
        return reference(pool, x, idx, weights, capacity, qat, collect_stats, valid)
    e, d, dt = pool.num_experts, x.shape[1], x.dtype
    slot, mk, inv, mf, keep = _plan(idx.reshape(-1), e, capacity, dt)
    buf = _Take.apply(x, inv, mf, slot, mk).view(e, capacity, d)
    w_gu, w_dn = _quant_weights(pool, qat)
    h = torch.bmm(buf, w_gu.to(dt))
    g, u = h.split(pool.hidden, dim=-1)
    out = torch.bmm(F.silu(g) * u, w_dn.to(dt)).view(e * capacity, d)
    y = _Take.apply(out, slot, mk, inv, mf) * weights.reshape(-1, 1).to(dt)
    dropped = 1.0 - keep.float().mean() if collect_stats else None
    return y.to(x.dtype), dropped


# --------------------------------------------------------------------------- nocap
# Owner order (Dec 10 2026): no capacity cap. Each expert's tokens are split
# into chunks of c = ceil(n / (M*e)); sum(ceil(count/c)) <= M*e + e always
# holds, so a fixed (M*e + e, c, d) buffer holds every token for any routing.
# Static shapes, (1 + 1/M)x expert compute, zero dropped assignments.
# Ported from `Research/c2k-enhancement-20261210/nocap.py`.
M = 4


class _ChunkMM(torch.autograd.Function):
    """y[k] = x[k] @ w[eid[k]] without keeping the gathered weights."""

    @staticmethod
    def forward(ctx, x, w, eid):
        ctx.save_for_backward(x, w, eid)
        return torch.bmm(x, w.index_select(0, eid))

    @staticmethod
    def backward(ctx, g):
        x, w, eid = ctx.saved_tensors
        gx = torch.bmm(g, w.index_select(0, eid).transpose(1, 2))
        gw = torch.zeros_like(w, dtype=torch.float32).index_add(
            0, eid, torch.bmm(x.transpose(1, 2), g).float())
        return gx, gw.to(w.dtype), None


def nocap_plan(flat_e: torch.Tensor, e: int, dt: torch.dtype, m: int | None = None):
    """(c, K, slot, inv, full, eid) for the uncapped chunked dispatch."""
    m = M if m is None else int(m)
    n, dev = flat_e.numel(), flat_e.device
    c = -(-n // (m * e))
    K = m * e + e
    ar = torch.arange(n, device=dev)
    cum = F.one_hot(flat_e, e).to(torch.int32).cumsum(0)
    pos = cum.gather(1, flat_e.unsqueeze(1)).squeeze(1).long() - 1
    chunks = (cum[-1].long() + c - 1) // c
    end = chunks.cumsum(0)
    start = end - chunks
    slot = (start[flat_e] + pos // c) * c + pos % c
    eid = (torch.arange(K, device=dev).unsqueeze(1) >= end.unsqueeze(0)).sum(1).clamp_max(e - 1)
    inv = torch.full((K * c,), n, dtype=torch.long, device=dev).scatter(0, slot, ar)
    full = inv < n
    return c, K, slot, inv.clamp_max(n - 1), full.unsqueeze(1).to(dt), eid


def nocap(pool, x, idx, weights, capacity, qat=False, collect_stats=True, valid=None,
          m: int | None = None):
    """Uncapped top-1 dispatch; anything the chunk plan cannot express (top-k > 1,
    a padding mask) uses the historical reference, capacity and all."""
    if idx.shape[1] != 1 or valid is not None:
        return reference(pool, x, idx, weights, capacity, qat, collect_stats, valid)
    e, d, dt = pool.num_experts, x.shape[1], x.dtype
    c, K, slot, inv, mf, eid = nocap_plan(idx.reshape(-1), e, dt, m)
    mk = torch.ones((), dtype=dt, device=x.device)
    buf = _Take.apply(x.to(dt), inv, mf, slot, mk).view(K, c, d)
    w_gu, w_dn = _quant_weights(pool, qat)
    g, u = _ChunkMM.apply(buf, w_gu.to(dt), eid).split(pool.hidden, dim=-1)
    out = _ChunkMM.apply(F.silu(g) * u, w_dn.to(dt), eid).reshape(K * c, d)
    y = _Take.apply(out, slot, mk, inv, mf) * weights.reshape(-1, 1).to(dt)
    return y.to(x.dtype), (x.new_zeros(()) if collect_stats else None)


def register(reg):
    reg.add(Variant(OPS, "reference", reference, Needs(),
                    "historical buffer + index_add path"))
    reg.add(Variant(OPS, "fast", fast, Needs(device=("cpu", "cuda"), top_k=1),
                    "capped: bidirectional gather, unique-slot plan, no padding-row scatter"))
    reg.add(Variant(OPS, "nocap", nocap, Needs(device=("cpu", "cuda"), top_k=1),
                    "uncapped chunked plan, (1+1/M)x expert compute, zero drops"))

"""Engram v2: multi-head hashed n-gram memory (DeepSeek, arXiv:2601.07372 ideas) for T64-CS.

Differences from the legacy HashedEngram (t64cs_hybrid.py):
  * K independent hash heads per n-gram order (prime-sized tables) -> collisions must coincide in all heads.
  * Per-row fetch of d_head elements; e_t = concat over orders x heads (d_mem = orders*K*d_head).
  * No RMSNorm on the raw memory (the legacy mem_norm re-scaled untrained random rows to unit RMS = noise).
  * Gate = sigmoid(RMSNorm(h).RMSNorm(W_K e)/sqrt(d)); value W_V e; W_V ZERO-initialised, so the module
    is an exact identity at step 0 (logits identical to the model without Engram).
  * Optional per-row symmetric INT8/INT4 fake quant (STE) applied to the fetched rows (QAT).
  * Telemetry: gate mean/hist, fraction of rows ever touched, per-order collision estimate.

Keys depend ONLY on token ids (plus the 2 left-context ids): on N64 the rows for position t can be requested
the moment token x_t is known (sampled), i.e. prefetched while the embedding/first layer runs.
Hash arithmetic is exact int64 with 32-bit masks and is evaluated on CPU for MPS (parity with legacy path).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_U32 = 0xFFFFFFFF
_GATE_BINS = 8


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True


def next_prime(n: int) -> int:
    n = max(2, int(n))
    while not is_prime(n):
        n += 1
    return n


def _splitmix(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def hash_multipliers(order: int, head: int, seed: int = 0) -> Tuple[int, ...]:
    """Deterministic odd 32-bit multipliers (one per n-gram position) plus a final mixer for (order, head)."""
    base = _splitmix((seed << 16) ^ (order << 8) ^ head)
    out = []
    for i in range(order + 1):
        base = _splitmix(base + i)
        out.append((base & _U32) | 1)
    return tuple(out)


def engram_v2_indices(input_ids: torch.Tensor, orders: Sequence[int], heads: int, rows: Sequence[int],
                      sentinel: int, left_ctx: Optional[torch.Tensor] = None, seed: int = 0
                      ) -> List[List[torch.Tensor]]:
    """idx[o][k]: (b, s) int64 row ids for order orders[o], head k. Pure function of token ids."""
    if input_ids.device.type == "mps":
        with torch.no_grad():
            r = engram_v2_indices(input_ids.detach().cpu(), orders, heads, rows, sentinel,
                                  None if left_ctx is None else left_ctx.detach().cpu(), seed)
        return [[t.to(input_ids.device) for t in per] for per in r]
    b, _ = input_ids.shape
    maxn = max(orders)
    pad = maxn - 1
    if left_ctx is None:
        left_ctx = torch.full((b, pad), sentinel, dtype=input_ids.dtype, device=input_ids.device)
    else:
        left_ctx = left_ctx[:, -pad:] if left_ctx.shape[1] >= pad else torch.cat(
            [torch.full((b, pad - left_ctx.shape[1]), sentinel, dtype=left_ctx.dtype, device=left_ctx.device),
             left_ctx], dim=1)
    full = torch.cat([left_ctx.to(input_ids.dtype), input_ids], dim=1).long()
    s = input_ids.shape[1]
    out = []
    for oi, n in enumerate(orders):
        per = []
        for k in range(heads):
            mult = hash_multipliers(n, k, seed)
            h = torch.zeros(b, s, dtype=torch.long, device=input_ids.device)
            for j in range(n):  # j = 0 oldest token of the n-gram
                tok = full[:, pad - (n - 1) + j: pad - (n - 1) + j + s]
                h = h ^ ((tok * mult[j]) & _U32)
            h = (h ^ (h >> 15)) & _U32
            h = (h * mult[n]) & _U32
            h = h ^ (h >> 13)
            per.append(h % int(rows[oi]))
        out.append(per)
    return out


def fake_quant_rows(w: torch.Tensor, bits: int, *, stored_scale: bool = False) -> torch.Tensor:
    """Symmetric per-row (last dim) fake quant with STE. bits in {4, 8}; scale = absmax/qmax."""
    qmax = float(2 ** (bits - 1) - 1)
    scale = w.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    if stored_scale:
        from experiments.t64_quality.qat_scales import fp16_row_scale
        scale = fp16_row_scale(scale)
        q = torch.round(w.float() / scale).clamp(-qmax - 1, qmax) * scale
        return q.detach() + (w - w.detach())
    q = torch.round(w / scale).clamp(-qmax - 1, qmax) * scale
    return w + (q - w).detach()


class EngramV2(nn.Module):
    """Drop-in for HashedEngram: forward(x, input_ids, left_ctx, qat) -> (x', gate_mean)."""

    def __init__(self, d_model: int, vocab_size: int, spec: Dict, rms_eps: float = 1e-6):
        super().__init__()
        self.orders = tuple(spec.get("orders", (2, 3)))
        self.heads = int(spec.get("heads", 4))
        self.d_head = int(spec.get("d_head", 64))
        rows = spec.get("rows", 131071)
        rows = list(rows) if isinstance(rows, (list, tuple)) else [rows] * len(self.orders)
        if len(rows) != len(self.orders):
            raise ValueError("rows must be an int or one int per order")
        self.rows = [next_prime(r) for r in rows]
        self.table_bits = int(spec.get("table_bits", 8))  # deployed/QAT row precision
        if self.table_bits not in (4, 8, 16):
            raise ValueError("table_bits must be 4, 8 or 16")
        self.seed = int(spec.get("seed", 0))
        self.sentinel = vocab_size
        self.d_mem = len(self.orders) * self.heads * self.d_head
        self.init_std = float(spec.get("init_std", 0.02))
        self.tables = nn.ParameterList(
            [nn.Parameter(torch.empty(self.rows[o], self.d_head))
             for o in range(len(self.orders)) for _ in range(self.heads)])
        self.k_proj = nn.Linear(self.d_mem, d_model, bias=False)
        self.v_proj = nn.Linear(self.d_mem, d_model, bias=False)
        self.h_norm = _RMS(d_model, rms_eps)
        self.k_norm = _RMS(d_model, rms_eps)
        self.scale = 1.0 / math.sqrt(d_model)
        for i, t in enumerate(self.tables):
            self.register_buffer(f"touched{i}", torch.zeros(t.shape[0], dtype=torch.bool))
        self.stats: Dict[str, float] = {}
        self.device_telemetry = False
        self.register_buffer("_device_stats", torch.zeros(_GATE_BINS + len(self.tables) + 1), persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for t in self.tables:
            nn.init.normal_(t, mean=0.0, std=self.init_std)
        nn.init.normal_(self.k_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.v_proj.weight)  # identity at init

    def table_params(self) -> int:
        return sum(t.numel() for t in self.tables)

    def forward(self, x, input_ids, left_ctx=None, qat: bool = False):
        idx = engram_v2_indices(input_ids, self.orders, self.heads, self.rows, self.sentinel, left_ctx, self.seed)
        rows = []
        flat = []
        for o in range(len(self.orders)):
            for k in range(self.heads):
                flat.append(idx[o][k])
                r = F.embedding(idx[o][k], self.tables[o * self.heads + k])
                if qat and self.table_bits < 16:
                    r = fake_quant_rows(r, self.table_bits, stored_scale=getattr(self, "qat_scale", "fp32") == "q15")
                elif qat and self.table_bits == 16 and getattr(self, "qat_scale", "fp32") == "q15":
                    r = r.half().float().detach() + (r - r.detach())
                rows.append(r)
        mem = torch.cat(rows, dim=-1)
        q = getattr(self, "_qat_quantize", _fq4) if qat else (lambda w: w)
        shared_linear = getattr(self, "_shared_c_engram_linear", None)
        if shared_linear is not None:
            if not qat:
                raise ValueError("shared-C engram requires QAT")
            k = shared_linear(mem, self.k_proj.weight)
            v = shared_linear(mem, self.v_proj.weight)
        else:
            k = F.linear(mem, q(self.k_proj.weight))
            v = F.linear(mem, q(self.v_proj.weight))
        epilogue = getattr(self, "_shared_c_engram_epilogue", None)
        if epilogue is None:
            gate = torch.sigmoid((self.h_norm(x) * self.k_norm(k)).sum(-1, keepdim=True) * self.scale)
            result = x + gate * v
        else:
            result, gate = epilogue(x, k, v, self.h_norm.weight, self.k_norm.weight)
        if self.training:
            with torch.no_grad():
                for i, ix in enumerate(flat):
                    getattr(self, f"touched{i}")[ix.reshape(-1)] = True
        if getattr(self, "collect_stats", True):
            self._telemetry(gate)
        return result, gate.mean()

    @torch.no_grad()
    def _telemetry(self, gate: torch.Tensor) -> None:
        g = gate.detach().float().flatten()
        hist = torch.histc(g, bins=_GATE_BINS, min=0.0, max=1.0) / g.numel()
        per_table = [getattr(self, f"touched{i}").float().mean() for i in range(len(self.tables))]
        vec_t = torch.cat([hist, torch.stack(per_table), g.mean().view(1)])
        # Keep telemetry on device during forward; materialize only when the
        # trainer asks for a log record outside the compiled step.
        self._device_stats.copy_(vec_t)

    @torch.no_grad()
    def read_device_stats(self) -> Dict[str, float]:
        """Materialize deferred telemetry once, after the model forward/log step."""
        return self._set_stats_from_values(self._device_stats.detach().cpu().tolist())

    def _set_stats_from_values(self, vec: List[float]) -> Dict[str, float]:
        hist_v = vec[:_GATE_BINS]
        occ = vec[_GATE_BINS:_GATE_BINS + len(self.tables)]
        st = {"engram_v2_gate_mean": vec[-1]}
        for b, hv in enumerate(hist_v):
            st[f"engram_v2_gate_hist{b}"] = hv
        st["engram_v2_touched_frac"] = sum(o * t.shape[0] for o, t in zip(occ, self.tables)) / sum(
            t.shape[0] for t in self.tables)
        for oi, n in enumerate(self.orders):
            f_all, coll_all = [], 1.0
            for k in range(self.heads):
                f = occ[oi * self.heads + k]
                f_all.append(f)
                M = self.rows[oi]
                nhat = -M * math.log(max(1.0 - f, 1.0 / M))  # linear-counting distinct keys
                lam = nhat / M
                coll_all *= 1.0 - math.exp(-lam)  # P(another key shares the slot) per head, independent heads
            st[f"engram_v2_touched_frac_o{n}"] = sum(f_all) / len(f_all)
            st[f"engram_v2_collision_single_head_o{n}"] = 1.0 - math.exp(
                -(-self.rows[oi] * math.log(max(1.0 - f_all[0], 1.0 / self.rows[oi]))) / self.rows[oi])
            st[f"engram_v2_collision_all_heads_o{n}"] = coll_all
        self.stats = st
        return st


class _RMS(nn.Module):
    def __init__(self, d: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def _fq4(w: torch.Tensor) -> torch.Tensor:
    from experiments.t64_quality.model import fake_quantize_tile_int4
    return fake_quantize_tile_int4(w)


def byte_report(spec: Dict, d_model: int = 512) -> Dict[str, float]:
    """ANALYTIC byte/size accounting. Per-row fp16 scale (2 B) included for INT4/INT8."""
    orders = tuple(spec.get("orders", (2, 3)))
    K = int(spec.get("heads", 4))
    dh = int(spec.get("d_head", 64))
    bits = int(spec.get("table_bits", 8))
    rows = spec.get("rows", 131071)
    rows = list(rows) if isinstance(rows, (list, tuple)) else [rows] * len(orders)
    rows = [next_prime(r) for r in rows]
    scale_b = 0 if bits == 16 else 2
    row_b = dh * bits / 8 + scale_b
    lookups = len(orders) * K
    total_rows = sum(r * K for r in rows)
    return {
        "lookups_per_token": lookups,
        "bytes_row": row_b,
        "bytes_fetched_per_token": lookups * row_b,
        "sector_bytes_per_token_512B": lookups * 512 * math.ceil(row_b / 512),
        "table_params": total_rows * dh,
        "table_bytes_deployed": total_rows * row_b,
        "table_bytes_fp32_ckpt": total_rows * dh * 4,
        "proj_params": 2 * len(orders) * K * dh * d_model,
        "d_mem": len(orders) * K * dh,
    }

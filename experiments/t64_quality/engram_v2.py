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


def order_heads(heads: int | Sequence[int], orders: Sequence[int]) -> tuple[int, ...]:
    counts = (heads,) * len(orders) if isinstance(heads, int) else tuple(heads)
    if len(counts) != len(orders) or any(type(k) is not int or k < 1 for k in counts):
        raise ValueError("heads must be a positive int or one positive int per order")
    return counts


def engram_v2_layout(spec: Dict, vocab_size: Optional[int] = None):
    """Return (orders, heads per order, realized rows per order), in table order.

    Hash tables round up to primes. A dense exact bigram table addresses all
    V*V real pairs plus V sentinel/current pairs. Current tokens are never padding.
    """
    orders = tuple(spec.get("orders", (2, 3)))
    if not orders or len(set(orders)) != len(orders) or any(type(n) is not int or n < 2 for n in orders):
        raise ValueError("orders must be distinct integers >= 2")
    counts = order_heads(spec.get("heads", 4), orders)
    rows = spec.get("rows", 131071)
    rows = tuple(rows) if isinstance(rows, (tuple, list)) else (rows,) * len(orders)
    if len(rows) != len(orders) or any(type(r) is not int or r < 2 for r in rows):
        raise ValueError("rows must be an int or one int >= 2 per order")
    realized = [next_prime(r) for r in rows]
    if spec.get("exact_bigram", False):
        if not vocab_size or 2 not in orders:
            raise ValueError("exact_bigram requires vocabulary size and order 2")
        i = orders.index(2)
        if counts[i] != 1 or rows[i] != vocab_size * (vocab_size + 1):
            raise ValueError("exact_bigram requires one head and V*(V+1) rows")
        realized[i] = rows[i]
    return orders, counts, tuple(realized)


def engram_v2_indices(input_ids: torch.Tensor, orders: Sequence[int], heads: int | Sequence[int], rows: Sequence[int],
                      sentinel: int, left_ctx: Optional[torch.Tensor] = None, seed: int = 0,
                      with_fp: bool = False, doc_bos: Optional[int] = None, *,
                      exact_bigram: bool = False, with_keys: bool = False):
    """idx[o][k]: (b, s) int64 row ids for order orders[o], head k. Pure function of token ids.

    with_fp=True additionally returns fp[o][k]: (b, s) int64 15-bit fingerprint of the pre-modulo hash
    (bits 17..31). Two distinct n-grams that collide on a row almost always differ in fp, so fp separates
    a repeated key from a real collision. Cost: one extra shift per lookup, no extra hashing.

    doc_bos: for packed documents (training with a document mask). History tokens that belong to an earlier
    document than the current position (a doc_bos token lies after them, up to and including the current
    position) are replaced by the sentinel, so a document's n-grams equal those of the same document run
    alone with sentinel left context. None keeps the original behaviour bit for bit.
    ``with_keys`` appends one collision-free radix key tensor per order for sampled
    telemetry. Keys fit signed int64 for C2K orders 2–4. This can be used without
    fingerprints, returning (idx, keys), or with both, returning (idx, fp, keys).
    """
    counts = order_heads(heads, orders)
    if exact_bigram and (2 not in orders or counts[orders.index(2)] != 1
                         or rows[orders.index(2)] != sentinel * (sentinel + 1)):
        raise ValueError("exact bigram index layout does not match vocabulary")
    if with_keys and (sentinel + 1) ** max(orders) > 2**63:
        raise ValueError("radix n-gram key exceeds int64")
    if input_ids.device.type == "mps":
        with torch.no_grad():
            r = engram_v2_indices(input_ids.detach().cpu(), orders, heads, rows, sentinel,
                                  None if left_ctx is None else left_ctx.detach().cpu(), seed, with_fp, doc_bos,
                                  exact_bigram=exact_bigram, with_keys=with_keys)
        def transfer(value):
            if isinstance(value, torch.Tensor):
                return value.to(input_ids.device)
            return type(value)(transfer(v) for v in value)
        return transfer(r)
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
    doc = None
    if doc_bos is not None:
        doc = (full == doc_bos).long().cumsum(dim=1)   # document index per position (BOS opens a new one)
    out, out_fp, keys = [], [], []
    for oi, n in enumerate(orders):
        per, per_fp = [], []
        tokens = []
        for j in range(n):  # j = 0 oldest token of the n-gram
            pos = pad - (n - 1) + j
            tok = full[:, pos:pos + s]
            if doc is not None and j < n - 1:
                same = doc[:, pos:pos + s] == doc[:, pad:]
                tok = torch.where(same, tok, torch.full_like(tok, sentinel))
            tokens.append(tok)
        if with_keys:
            key = tokens[0]
            for tok in tokens[1:]:
                key = key * (sentinel + 1) + tok
            keys.append(key)
        if n == 2 and exact_bigram:
            ix = tokens[0] * sentinel + tokens[1]
            out.append([ix])
            if with_fp:
                out_fp.append([torch.zeros_like(ix)])  # no aliases to disambiguate
            continue
        for k in range(counts[oi]):
            mult = hash_multipliers(n, k, seed)
            h = torch.zeros(b, s, dtype=torch.long, device=input_ids.device)
            for j, tok in enumerate(tokens):
                h = h ^ ((tok * mult[j]) & _U32)
            h = (h ^ (h >> 15)) & _U32
            h = (h * mult[n]) & _U32
            h = h ^ (h >> 13)
            per.append(h % int(rows[oi]))
            if with_fp:
                per_fp.append((h >> 17) & 0x7FFF)
        out.append(per)
        if with_fp:
            out_fp.append(per_fp)
    if with_keys:
        return (out, out_fp, keys) if with_fp else (out, keys)
    return (out, out_fp) if with_fp else out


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
        self.orders, self.head_counts, rows = engram_v2_layout(spec, vocab_size)
        self.heads = spec.get("heads", 4)
        self.exact_bigram = spec.get("exact_bigram", False)
        self.table_slices = []
        offset = 0
        for count in self.head_counts:
            self.table_slices.append(range(offset, offset + count))
            offset += count
        self.d_head = int(spec.get("d_head", 64))
        self.rows = list(rows)
        self.table_bits = int(spec.get("table_bits", 8))  # deployed/QAT row precision
        if self.table_bits not in (4, 8, 16):
            raise ValueError("table_bits must be 4, 8 or 16")
        self.seed = int(spec.get("seed", 0))
        self.sentinel = vocab_size
        self.d_mem = sum(self.head_counts) * self.d_head
        self.init_std = float(spec.get("init_std", 0.02))
        self.tables = nn.ParameterList(
            [nn.Parameter(torch.empty(self.rows[o], self.d_head))
             for o, count in enumerate(self.head_counts) for _ in range(count)])
        self.k_proj = nn.Linear(self.d_mem, d_model, bias=False)
        self.v_proj = nn.Linear(self.d_mem, d_model, bias=False)
        self.h_norm = _RMS(d_model, rms_eps)
        self.k_norm = _RMS(d_model, rms_eps)
        self.scale = 1.0 / math.sqrt(d_model)
        for i, t in enumerate(self.tables):
            self.register_buffer(f"touched{i}", torch.zeros(t.shape[0], dtype=torch.bool))
            # Telemetry-only state, never part of the checkpoint: per-log-window occupancy delta and a
            # 15-bit first-owner fingerprint per row (used to tell a repeated key from a real collision).
            self.register_buffer(f"window_touched{i}", torch.zeros(t.shape[0], dtype=torch.bool), persistent=False)
            self.register_buffer(f"fp{i}", torch.full((t.shape[0],), -1, dtype=torch.int16), persistent=False)
        self.register_buffer("_win_lookups", torch.zeros(len(self.tables), dtype=torch.float64), persistent=False)
        self.register_buffer("_win_collisions", torch.zeros(len(self.tables), dtype=torch.float64), persistent=False)
        self.register_buffer("_win_positions", torch.zeros(len(self.orders), dtype=torch.float64), persistent=False)
        self.register_buffer("_win_collisions_all", torch.zeros(len(self.orders), dtype=torch.float64),
                             persistent=False)
        self._window_primed = False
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
        stats_fp = bool(self.training and getattr(self, "collect_stats", True))
        if stats_fp:
            idx, fp = engram_v2_indices(input_ids, self.orders, self.heads, self.rows, self.sentinel,
                                        left_ctx, self.seed, with_fp=True,
                                        doc_bos=getattr(self, "doc_bos", None), exact_bigram=self.exact_bigram)
        else:
            idx, fp = engram_v2_indices(input_ids, self.orders, self.heads, self.rows, self.sentinel,
                                        left_ctx, self.seed,
                                        doc_bos=getattr(self, "doc_bos", None), exact_bigram=self.exact_bigram), None
        rows = []
        flat = []
        for o, table_range in enumerate(self.table_slices):
            for k, i in enumerate(table_range):
                flat.append(idx[o][k])
                r = F.embedding(idx[o][k], self.tables[i])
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
            self._track_rows(flat, None if fp is None else [t for per in fp for t in per])
        if getattr(self, "collect_stats", True):
            self._telemetry(gate)
        return result, gate.mean()

    @torch.no_grad()
    def _track_rows(self, rows, fingerprints=None) -> None:
        """Shared training-only telemetry for the reference and optimized forwards."""
        if not self._window_primed:
            # Inherited rows are not newly touched in the first resumed window.
            for i in range(len(self.tables)):
                getattr(self, f"window_touched{i}").copy_(getattr(self, f"touched{i}"))
            self._window_primed = True
        if fingerprints is not None:
            for oi, table_range in enumerate(self.table_slices):
                all_mask = None
                for i in table_range:
                    flat_ix = rows[i].reshape(-1)
                    f = fingerprints[i].reshape(-1).to(torch.int16)
                    fp_buf = getattr(self, f"fp{i}")
                    old = fp_buf[flat_ix]
                    unseen = old < 0
                    diff = (~unseen) & (old != f)
                    self._win_lookups[i] += float(flat_ix.numel())
                    self._win_collisions[i] += diff.sum()
                    all_mask = diff if all_mask is None else (all_mask & diff)
                    fp_buf.scatter_(0, flat_ix, torch.where(unseen, f, old))
                self._win_positions[oi] += all_mask.numel()
                self._win_collisions_all[oi] += all_mask.sum()
        for i, ix in enumerate(rows):
            getattr(self, f"touched{i}")[ix.reshape(-1)] = True

    @torch.no_grad()
    def _telemetry(self, gate: torch.Tensor) -> None:
        g = gate.detach().float().flatten()
        hist = torch.histc(g, bins=_GATE_BINS, min=0.0, max=1.0) / g.numel()
        # Keep telemetry on device during forward; materialize only when the
        # trainer asks for a log record outside the compiled step.
        self._device_stats[:_GATE_BINS] = hist
        self._device_stats[-1] = g.mean()

    @torch.no_grad()
    def read_device_stats(self, reset: bool = True) -> Dict[str, float]:
        """Materialize deferred telemetry once, after the model forward/log step, and reset the window.

        reset=False is a read-only view used inside the forward (model.last_stats); it leaves the window
        counters and the per-row window mask untouched so the log read still sees the full window. Only
        reads that pass reset=True (the log path) consume the window.

        touched_frac / touched_frac_oN are rows FIRST touched in this log window / rows (per order); the
        cumulative variants are provided separately. collision_single_head_oN is the measured fraction of
        window lookups whose row was already owned by a different 15-bit key fingerprint; collision_all_heads_oN
        requires every head of the n-gram to hit a foreign owner at the same position. Same-key repeats hash
        to the same row and fingerprint, so they count as hits, not collisions. Rows inherited from a
        checkpoint have no fingerprint yet and adopt the first key seen after resume (no collision counted
        for that first sighting), so the counters measure collisions observed on collection-enabled forwards
        in this process. Zero denominators mean unsampled, not a measured zero collision rate."""
        vec = self._device_stats.detach().cpu().tolist()
        st: Dict[str, float] = {"engram_v2_gate_mean": vec[-1]}
        for b, hv in enumerate(vec[:_GATE_BINS]):
            st[f"engram_v2_gate_hist{b}"] = hv
        lookup_counts = torch.stack((self._win_lookups, self._win_collisions))
        lookup_counts = torch.stack([part.sum(-1) for part in lookup_counts.split(self.head_counts, dim=-1)], dim=-1)
        sampled_look, head_coll, sampled_pos, all_coll = torch.cat(
            (lookup_counts, self._win_positions[None], self._win_collisions_all[None])
        ).cpu().tolist()
        total_new = total_rows = total_occ = 0
        for oi, n in enumerate(self.orders):
            f_win, f_cum, rows_o = [], [], 0
            for i in self.table_slices[oi]:
                touched = getattr(self, f"touched{i}")
                window = getattr(self, f"window_touched{i}")
                m_rows = int(touched.numel())
                new = int((touched & ~window).sum())
                occ = int(touched.sum())
                if reset:
                    window.copy_(touched)
                f_win.append(new / m_rows)
                f_cum.append(occ / m_rows)
                rows_o += m_rows
                total_new += new
                total_occ += occ
                total_rows += m_rows
            st[f"engram_v2_touched_frac_o{n}"] = sum(f_win) / len(f_win)
            st[f"engram_v2_touched_frac_cum_o{n}"] = sum(f_cum) / len(f_cum)
            look, pos = sampled_look[oi], sampled_pos[oi]
            st[f"engram_v2_collision_lookups_o{n}"] = int(look)
            st[f"engram_v2_collision_positions_o{n}"] = int(pos)
            st[f"engram_v2_collision_single_head_o{n}"] = head_coll[oi] / look if look else 0.0
            st[f"engram_v2_collision_all_heads_o{n}"] = all_coll[oi] / pos if pos else 0.0
        st["engram_v2_touched_frac"] = total_new / total_rows if total_rows else 0.0
        st["engram_v2_touched_frac_cum"] = total_occ / total_rows if total_rows else 0.0
        if reset:
            self._win_lookups.zero_()
            self._win_collisions.zero_()
            self._win_positions.zero_()
            self._win_collisions_all.zero_()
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


def byte_report(spec: Dict, d_model: int = 512, vocab_size: Optional[int] = None) -> Dict[str, float]:
    """ANALYTIC byte/size accounting. Per-row fp16 scale (2 B) included for INT4/INT8."""
    _, counts, rows = engram_v2_layout(spec, vocab_size)
    dh = int(spec.get("d_head", 64))
    bits = int(spec.get("table_bits", 8))
    scale_b = 0 if bits == 16 else 2
    row_b = dh * bits / 8 + scale_b
    lookups = sum(counts)
    total_rows = sum(r * k for r, k in zip(rows, counts))
    return {
        "lookups_per_token": lookups,
        "bytes_row": row_b,
        "bytes_fetched_per_token": lookups * row_b,
        "sector_bytes_per_token_512B": lookups * 512 * math.ceil(row_b / 512),
        "table_params": total_rows * dh,
        "table_bytes_deployed": total_rows * row_b,
        "table_bytes_fp32_ckpt": total_rows * dh * 4,
        "proj_params": 2 * lookups * dh * d_model,
        "d_mem": lookups * dh,
    }

"""Opt-in library and training-stack optimizations for T64-CS Hybrid (train_t64cs.py & bench_step.py).

Every optimization in this module is default-OFF. When no flags are enabled, model construction,
forward/backward math, RNG state progression, and checkpoint payloads stay 100% byte-identical.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.t64_quality.model import RMSNorm, fake_quantize_tile_int4
from experiments.t64_quality import moe_lookahead as mla


# ---------------------------------------------------------------------------
# 1. Single-tensor RoPE & SDPA Backend / Native GQA hooks
# ---------------------------------------------------------------------------

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_rope_single(q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding to a single tensor q (used when kv_share_loops reuses K/V at r > 0)."""
    cos_u = cos.unsqueeze(0).unsqueeze(0)
    sin_u = sin.unsqueeze(0).unsqueeze(0)
    return (q * cos_u) + (rotate_half(q) * sin_u)


def _probe_sdpa_enable_gqa() -> bool:
    """Return True if F.scaled_dot_product_attention supports enable_gqa=True on this PyTorch version."""
    import inspect
    try:
        sig = inspect.signature(F.scaled_dot_product_attention)
        return "enable_gqa" in sig.parameters
    except (ValueError, TypeError):
        return "enable_gqa" in (F.scaled_dot_product_attention.__doc__ or "")


HAS_SDPA_GQA = _probe_sdpa_enable_gqa()


def make_sdpa_context_fn(flags: Sequence[str], device: torch.device) -> Callable[[], Any]:
    """Build a context manager factory selecting requested SDPA backends on CUDA."""
    if device.type != "cuda":
        return contextlib.nullcontext
    want_flash = "sdpa_flash" in flags
    want_mem = "sdpa_mem_efficient" in flags
    want_cudnn = "sdpa_cudnn" in flags
    want_math = "sdpa_math" in flags
    if not (want_flash or want_mem or want_cudnn or want_math):
        return contextlib.nullcontext

    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        backends = []
        if want_flash:
            backends.append(SDPBackend.FLASH_ATTENTION)
        if want_mem:
            backends.append(SDPBackend.EFFICIENT_ATTENTION)
        if want_cudnn and hasattr(SDPBackend, "CUDNN_ATTENTION"):
            backends.append(SDPBackend.CUDNN_ATTENTION)
        if want_math:
            backends.append(SDPBackend.MATH)
        if not backends:
            return contextlib.nullcontext
        return lambda: sdpa_kernel(backends)
    except ImportError:
        return lambda: torch.backends.cuda.sdp_kernel(
            enable_flash=want_flash,
            enable_mem_efficient=want_mem,
            enable_math=want_math,
        )


# ---------------------------------------------------------------------------
# 2. Vectorized On-Device MoE Route Telemetry & Deferred Stats
# ---------------------------------------------------------------------------

@torch.no_grad()
def vectorized_route_telemetry(
    idx_steps: Sequence[torch.Tensor],
    b: int,
    s: int,
    num_experts: int,
    top_k: int,
    capacity_factor: float,
    expert_bytes: int,
    cache_slots: Tuple[int, ...] = (0, 1, 2),
) -> Dict[str, object]:
    """Drop-in replacement for moe_lookahead.route_telemetry with ONE device-to-host sync instead of 50."""
    if not idx_steps:
        out: Dict[str, object] = {
            "entropy_per_step": [], "overflow_per_step": [], "consecutive_reuse_per_step": [],
            "entropy_mean": 0.0, "entropy_min": 0.0, "overflow_mean": 0.0,
            "consecutive_reuse_mean": 0.0, "routed_steps": 0,
        }
        for c in cache_slots:
            out["bytes_per_token_cache%d" % c] = 0.0
        return out

    n = b * s
    cap = max(1, math.ceil(capacity_factor * n * top_k / num_experts))
    R = len(idx_steps)
    # Stack all routed steps: (R, b, s, k)
    stacked = torch.stack([idx.view(b, s, top_k) for idx in idx_steps], dim=0)
    flat = stacked.reshape(R, -1)  # (R, n*k)
    # One-hot counts across all R steps simultaneously: (R, num_experts)
    counts = F.one_hot(flat.long(), num_experts).float().sum(dim=1)
    totals = counts.sum(dim=-1, keepdim=True).clamp_min(1.0)
    p = counts / totals
    ent_t = -(p * torch.log(p.clamp_min(1e-12))).sum(dim=-1) / math.log(num_experts)
    ovf_t = (counts - cap).clamp_min(0.0).sum(dim=-1) / totals.squeeze(-1)

    max_m = max([1] + [c // top_k for c in cache_slots if c // top_k >= 1])
    hit_by_m: Dict[int, torch.Tensor] = {}
    if s > 1:
        cum_hit = torch.zeros(R, b, s - 1, top_k, dtype=torch.bool, device=stacked.device)
        for j in range(1, max_m + 1):
            if s - j >= 1:
                prev = stacked[:, :, : s - j]
                cur = stacked[:, :, j:]
                h = (cur.unsqueeze(-1) == prev.unsqueeze(-2)).any(-1)
                cum_hit[:, :, j - 1 :] |= h
            hit_by_m[j] = cum_hit.float().mean(dim=(1, 2, 3))  # (R,)

        # Single device-to-host transfer of all scalars!
        pack = torch.cat([ent_t, ovf_t] + [hit_by_m[m] for m in sorted(hit_by_m)], dim=0).cpu().tolist()
        ent = pack[:R]
        ovf = pack[R : 2 * R]
        m_keys = sorted(hit_by_m)
        m_vals = {m_keys[idx_m]: pack[(2 + idx_m) * R : (3 + idx_m) * R] for idx_m in range(len(m_keys))}
        reuse = m_vals[1]
        miss_bytes = {}
        for c in cache_slots:
            m = c // top_k
            if m >= 1:
                miss_bytes[c] = sum(top_k * (1.0 - hv) * expert_bytes for hv in m_vals[m])
            else:
                miss_bytes[c] = float(R * top_k * expert_bytes)
    else:
        pack = torch.cat([ent_t, ovf_t], dim=0).cpu().tolist()
        ent = pack[:R]
        ovf = pack[R : 2 * R]
        reuse = []
        miss_bytes = {c: 0.0 for c in cache_slots}

    out = {
        "entropy_per_step": ent,
        "overflow_per_step": ovf,
        "consecutive_reuse_per_step": reuse,
        "entropy_mean": sum(ent) / max(1, len(ent)),
        "entropy_min": min(ent) if ent else 0.0,
        "overflow_mean": sum(ovf) / max(1, len(ovf)),
        "consecutive_reuse_mean": sum(reuse) / max(1, len(reuse)) if reuse else 0.0,
        "routed_steps": R,
    }
    for c in cache_slots:
        out["bytes_per_token_cache%d" % c] = miss_bytes[c]
    return out


# ---------------------------------------------------------------------------
# 3. Cross-Entropy Optimizations (bf16 direct, chunked fp32, Liger, CCE)
# ---------------------------------------------------------------------------

class _ChunkedCrossEntropyFunction(torch.autograd.Function):
    """Exact fp32 cross-entropy over token chunks in both forward and backward.

    Never materializes the full (B*S, V) fp32 logits or fp32 grad_logits tensor in HBM:
    each chunk of `chunk_tokens` rows is cast to fp32, reduced, and freed immediately.
    """

    @staticmethod
    def forward(ctx, logits: torch.Tensor, targets: torch.Tensor, chunk_tokens: int = 2048) -> torch.Tensor:
        flat_logits = logits.reshape(-1, logits.shape[-1])
        flat_targets = targets.reshape(-1)
        n = flat_logits.shape[0]
        valid_mask = flat_targets != -100
        valid_count = valid_mask.to(torch.int32).sum()

        total_nll = flat_logits.new_zeros((), dtype=torch.float32)
        for start in range(0, n, chunk_tokens):
            end = min(start + chunk_tokens, n)
            t_chunk = flat_targets[start:end]
            m_chunk = valid_mask[start:end]
            l_chunk = flat_logits[start:end].float()
            log_probs = F.log_softmax(l_chunk, dim=-1)
            safe_t = torch.where(m_chunk, t_chunk, torch.zeros_like(t_chunk))
            picked = -log_probs.gather(1, safe_t.unsqueeze(1)).squeeze(1)
            total_nll = total_nll + (picked * m_chunk.float()).sum()

        ctx.save_for_backward(logits, targets, valid_count)
        ctx.chunk_tokens = chunk_tokens
        return total_nll / valid_count.float().clamp_min(1.0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        logits, targets, valid_count = ctx.saved_tensors
        chunk_tokens: int = ctx.chunk_tokens
        orig_shape = logits.shape
        V = orig_shape[-1]
        flat_logits = logits.reshape(-1, V)
        flat_targets = targets.reshape(-1)
        n = flat_logits.shape[0]

        grad_logits = torch.empty_like(flat_logits)
        scale = (grad_output.float() / valid_count.float().clamp_min(1.0))

        for start in range(0, n, chunk_tokens):
            end = min(start + chunk_tokens, n)
            t_chunk = flat_targets[start:end]
            m_chunk = (t_chunk != -100)
            l_chunk = flat_logits[start:end].float()
            probs = F.softmax(l_chunk, dim=-1)
            safe_t = torch.where(m_chunk, t_chunk, torch.zeros_like(t_chunk))
            probs.scatter_add_(1, safe_t.unsqueeze(1), -torch.ones_like(safe_t, dtype=torch.float32).unsqueeze(1))
            probs.mul_(m_chunk.float().unsqueeze(1) * scale)
            grad_logits[start:end] = probs.to( logits.dtype)

        return grad_logits.view(orig_shape), None, None


def chunked_fp32_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, chunk_tokens: int = 2048) -> torch.Tensor:
    """Compute exact fp32 cross-entropy in token chunks without allocating a full (B*S, V) fp32 tensor."""
    return _ChunkedCrossEntropyFunction.apply(logits, targets, chunk_tokens)


def bf16_direct_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Pass bf16 logits directly to F.cross_entropy (CUDA kernel accumulates log-softmax in fp32 registers)."""
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100).float()


def build_loss_fn(flags: Sequence[str]) -> Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]:
    if "fused_ce_triton" in flags:
        try:
            from experiments.t64_quality.triton_kernels_v1 import triton_cross_entropy
            return triton_cross_entropy
        except ImportError:
            return chunked_fp32_cross_entropy
    if "liger_flce" in flags:
        try:
            from liger_kernel.transformers import LigerCrossEntropyLoss
            ce_mod = LigerCrossEntropyLoss(ignore_index=-100)
            return lambda logits, y: ce_mod(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)).float()
        except ImportError:
            return chunked_fp32_cross_entropy
    if "cut_ce" in flags:
        try:
            from cut_cross_entropy import cross_entropy as cce_fn
            return lambda logits, y: cce_fn(logits, y, ignore_index=-100).float()
        except ImportError:
            return chunked_fp32_cross_entropy
    if "fused_ce_chunked" in flags:
        return chunked_fp32_cross_entropy
    if "fused_ce_bf16" in flags:
        return bf16_direct_cross_entropy
    return None


# ---------------------------------------------------------------------------
# 4. In-Place Sparse/Coalesced Engram Gradient Accumulation Across Micro-Batches
# ---------------------------------------------------------------------------

class _InPlaceGradEmbedding(torch.autograd.Function):
    """Embedding lookup that accumulates gradients directly into weight.grad via index_add_.

    During grad_accum > 1 micro-batches, standard F.embedding allocates a dense (rows, d_head)
    fp32 tensor (3.22 GB across 8 Engram tables), zero-fills it, scatters 8,192 rows, and runs a
    dense 3.22 GB addition into weight.grad on EVERY micro-batch (~193 GB/step wasted HBM traffic).
    This autograd function scatters only the active (B*S, d_head) rows (33.6 MB/micro-batch) directly
    into weight.grad, producing the exact same final weight.grad before clip_grad_norm_ and opt.step().
    """

    @staticmethod
    def forward(ctx, weight: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        ctx.weight = weight
        ctx.save_for_backward(indices)
        return F.embedding(indices, weight)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (indices,) = ctx.saved_tensors
        weight: torch.Tensor = ctx.weight
        if weight.requires_grad:
            flat_idx = indices.reshape(-1)
            flat_grad = grad_output.reshape(-1, weight.shape[-1]).to(weight.dtype)
            if weight.grad is None:
                weight.grad = torch.zeros_like(weight)
            weight.grad.index_add_(0, flat_idx, flat_grad)
        return None, None


def inplace_grad_embedding(indices: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # AOTAutograd cannot represent side effects on parameter.grad. Direct callers
    # still get functional gradients even if they compile outside the trainer.
    if torch._dynamo.is_compiling():
        return F.embedding(indices, weight)
    if not torch.is_grad_enabled() or not weight.requires_grad or torch.distributed.is_initialized():
        return F.embedding(indices, weight)
    return _InPlaceGradEmbedding.apply(weight, indices)


class DeferredEmbeddingGrads:
    """Retain only gathered row gradients; scatter once per table before clipping.

    Eager single-process backward only. Uses dense AdamW unchanged after flush.
    This changes floating point summation order, not the optimizer semantics.
    """
    def __init__(self):
        self.pending = {}

    def embedding(self, indices, weight):
        if not torch.is_grad_enabled() or not weight.requires_grad:
            return F.embedding(indices, weight)
        if torch._dynamo.is_compiling() or torch.distributed.is_initialized():
            raise RuntimeError("engram_defer_scatter requires eager single-process training")
        return _DeferredEmbedding.apply(weight, indices, self)

    @torch.no_grad()
    def flush(self):
        for weight, pieces in self.pending.values():
            if weight.grad is None:
                weight.grad = torch.zeros_like(weight)
            indices = torch.cat([p[0] for p in pieces])
            gradients = torch.cat([p[1] for p in pieces])
            weight.grad.index_add_(0, indices, gradients)
        self.pending.clear()


class _DeferredEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, indices, accumulator):
        ctx.weight, ctx.accumulator = weight, accumulator
        ctx.save_for_backward(indices)
        return F.embedding(indices, weight)

    @staticmethod
    def backward(ctx, grad_output):
        (indices,) = ctx.saved_tensors
        weight = ctx.weight
        entry = ctx.accumulator.pending.setdefault(id(weight), (weight, []))
        entry[1].append((indices.reshape(-1), grad_output.reshape(-1, weight.shape[-1]).to(weight.dtype).detach()))
        return None, None, None


# Only implemented flags are accepted. Alternative implementations are mutually exclusive.
MODEL_OPT_FLAGS = frozenset({
    "defer_telemetry", "moe_telemetry_log_only", "s2_no_sync", "sdpa_flash", "sdpa_mem_efficient", "sdpa_cudnn", "sdpa_math", "sdpa_enable_gqa",
    "fused_ce_chunked", "fused_ce_bf16", "fused_ce_triton", "liger_flce", "cut_ce",
    "qat_fast", "qat_loop_cache", "engram_fast", "engram_sparse_adam", "engram_defer_scatter",
    "engram_vector_hash", "engram_pack_projections", "pack_projections",
    "moe_fast_compact", "moe_grouped_mm", "moe_triton", "adamw_capturable", "pinned_prefetch",
})


def validate_flags(flags, compile_mode="off"):
    flags = set(flags)
    unknown = flags - MODEL_OPT_FLAGS
    if unknown:
        raise ValueError(f"Unknown or unimplemented optimization flags: {sorted(unknown)}")
    for alternatives in (
        {"moe_fast_compact", "moe_grouped_mm", "moe_triton"},
        {"fused_ce_chunked", "fused_ce_bf16", "fused_ce_triton", "liger_flce", "cut_ce"},
        {"engram_sparse_adam", "engram_defer_scatter"},
        {"sdpa_flash", "sdpa_mem_efficient", "sdpa_cudnn", "sdpa_math"},
    ):
        if len(flags & alternatives) > 1:
            raise ValueError(f"Choose one optimization from {sorted(alternatives)}")
    if compile_mode != "off" and flags.intersection({"engram_defer_scatter", "qat_loop_cache", "qat_fast"}):
        raise ValueError("compile is not supported with gradient side effects or QAT loop caches; use --compile off")
    return flags


# ---------------------------------------------------------------------------
# 5. Permutation-Free QAT 8x64 Tile Fake-Quant & Per-Microbatch Loop Weight Cache
# ---------------------------------------------------------------------------

def fast_fake_quantize_tile_int4_pytorch(
    w: torch.Tensor, tile_rows: int = 8, tile_cols: int = 64
) -> torch.Tensor:
    """Permutation-free 8x64 tile INT4 fake-quantization (exact match to model.fake_quantize_tile_int4).

    Eliminates both .permute(0, 2, 1, 3) and .contiguous() copies by reducing directly over dims (1, 3).
    """
    rows, cols = w.shape
    if cols % tile_cols:
        pad = tile_cols - cols % tile_cols
        return fast_fake_quantize_tile_int4_pytorch(F.pad(w, (0, pad)), tile_rows, tile_cols)[:, :cols]
    w_tiles = w.view(rows // tile_rows, tile_rows, cols // tile_cols, tile_cols)
    scales = w_tiles.detach().abs().amax(dim=(1, 3), keepdim=True).div_(7.0).clamp_(min=1e-8)
    w_quant = torch.round(w_tiles.detach() / scales).clamp_(-8.0, 7.0).mul_(scales)
    return (w_tiles + (w_quant - w_tiles.detach())).view(rows, cols)


def fast_fq_stacked_pytorch(w: torch.Tensor, tile_rows: int = 8, tile_cols: int = 64) -> torch.Tensor:
    """Permutation-free INT4 tile fake-quant on stacked (E, din, dout) expert weights using (dout, din) tiles.

    Sincew has shape (E, din, dout), a (tile_rows=8 along dout, tile_cols=64 along din) tile in w.transpose(1, 2)
    is simply a (tile_cols=64 along din, tile_rows=8 along dout) tile in w directly!
    Eliminates w.transpose(1, 2).reshape(...) and .view(...).transpose(1, 2) copies completely.
    """
    e, din, dout = w.shape
    if din % tile_cols or dout % tile_rows:
        wt = w.transpose(1, 2).reshape(e * dout, din)
        return fast_fake_quantize_tile_int4_pytorch(wt, tile_rows, tile_cols).view(e, dout, din).transpose(1, 2)
    # In w of shape (E, din, dout): din is tiled by tile_cols (64), dout is tiled by tile_rows (8)!
    w_tiles = w.view(e, din // tile_cols, tile_cols, dout // tile_rows, tile_rows)
    scales = w_tiles.detach().abs().amax(dim=(2, 4), keepdim=True).div_(7.0).clamp_(min=1e-8)
    w_quant = torch.round(w_tiles.detach() / scales).clamp_(-8.0, 7.0).mul_(scales)
    return (w_tiles + (w_quant - w_tiles.detach())).view(e, din, dout)


# ---------------------------------------------------------------------------
# 6. Fast MoE Top-1 Dispatch (`compact` and `grouped_mm`)
# ---------------------------------------------------------------------------

def moe_forward_compact(
    pool: nn.Module,
    x: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    capacity: int,
    qat: bool = False,
    fq_stacked_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    loop_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Optimized static MoE dispatch eliminating k=1 flat_tok copies, atomic y.index_add_, and strided split."""
    from experiments.t64_quality.t64cs_hybrid import _expert_positions, _fq_stacked
    fq_fn = fq_stacked_fn or _fq_stacked
    n, d = x.shape
    k = idx.shape[1]
    e = pool.num_experts

    if loop_cache is not None and "w_gu" in loop_cache:
        w_gu, w_dn = loop_cache["w_gu"], loop_cache["w_dn"]
    else:
        w_gu = fq_fn(pool.w_gate_up) if qat else pool.w_gate_up
        w_dn = fq_fn(pool.w_down) if qat else pool.w_down
        if loop_cache is not None:
            loop_cache["w_gu"] = w_gu
            loop_cache["w_dn"] = w_dn

    if k == 1 and pool.dispatch_mode == "static":
        flat_e = idx.squeeze(1)
        flat_w = weights.squeeze(1)
        pos = _expert_positions(flat_e, e, static=True)
        keep = pos < capacity
        dummy = e * capacity
        slot = torch.where(keep, flat_e * capacity + pos, dummy)
        buf = x.new_zeros(e * capacity + 1, d)
        buf.index_add_(0, slot, x * keep.unsqueeze(1).to(x.dtype))
        expert_buf = buf[: e * capacity]

        h = torch.bmm(expert_buf.view(e, capacity, d), w_gu.to(buf.dtype))
        g, u = h.chunk(2, dim=-1)
        act = F.silu(g) * u
        if torch.is_grad_enabled():
            out = torch.bmm(act, w_dn.to(buf.dtype)).view(e * capacity, d)
        else:
            # Validation/inference can run with the training allocator already
            # near its limit. Stream expert down-projections so the full
            # (experts * capacity * d_model) output is never resident at once.
            y = x.new_zeros(n, d)
            for expert in range(e):
                expert_out = torch.mm(act[expert], w_dn[expert].to(buf.dtype))
                expert_keep = keep & (flat_e == expert)
                safe_pos = torch.where(expert_keep, pos, torch.zeros_like(pos))
                selected = expert_out.index_select(0, safe_pos)
                selected = torch.where(expert_keep.unsqueeze(1), selected, torch.zeros_like(selected))
                scale = (flat_w.to(expert_out.dtype) * expert_keep.to(expert_out.dtype)).unsqueeze(1)
                y = y + selected * scale
            return y.to(x.dtype), 1.0 - keep.float().mean()
        # Avoid copying the full expert-output buffer just to add a dropped-token
        # sentinel row; masked tokens gather row 0 and are zeroed below.
        safe_slot = torch.where(keep, slot, torch.zeros_like(slot))
        selected = out.index_select(0, safe_slot)
        selected = torch.where(keep.unsqueeze(1), selected, torch.zeros_like(selected))
        scale = (flat_w.to(out.dtype) * keep.to(out.dtype)).unsqueeze(1)
        y = (selected * scale).to(x.dtype)
        dropped = 1.0 - keep.float().mean()
        return y, dropped

    # Fallback for top_k > 1 or legacy mode
    return getattr(pool, "_orig_forward", pool.forward)(x, idx, weights, capacity, qat=qat)


def moe_forward_grouped_mm(
    pool: nn.Module,
    x: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    capacity: int,
    qat: bool = False,
    fq_stacked_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    loop_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Token-compacted MoE dispatch using torch._grouped_mm (or active-only per-expert GEMM fallback).

    Respects the exact per-expert capacity limit of static dispatch (tokens with pos >= capacity are masked to 0),
    but only executes expert GEMMs on the active kept tokens (<= N = 8,192 rows) instead of E * capacity = 16,390 rows.
    """
    from experiments.t64_quality.t64cs_hybrid import _expert_positions, _fq_stacked
    fq_fn = fq_stacked_fn or _fq_stacked
    n, d = x.shape
    k = idx.shape[1]
    e = pool.num_experts
    if k != 1:
        return moe_forward_compact(pool, x, idx, weights, capacity, qat, fq_fn, loop_cache)

    if loop_cache is not None and "w_gu" in loop_cache:
        w_gu, w_dn = loop_cache["w_gu"], loop_cache["w_dn"]
    else:
        w_gu = fq_fn(pool.w_gate_up) if qat else pool.w_gate_up
        w_dn = fq_fn(pool.w_down) if qat else pool.w_down
        if loop_cache is not None:
            loop_cache["w_gu"] = w_gu
            loop_cache["w_dn"] = w_dn

    flat_e = idx.squeeze(1)
    flat_w = weights.squeeze(1)
    pos = _expert_positions(flat_e, e, static=True)
    keep = pos < capacity

    # Sort tokens by expert id (with dropped tokens pushed to expert e at the end)
    sort_key = torch.where(keep, flat_e, e)
    perm = torch.argsort(sort_key, stable=True)
    sorted_x = x.index_select(0, perm)
    counts = F.one_hot(sort_key.long(), e + 1).to(torch.int32).sum(dim=0)[:e]  # (E,) active kept tokens per expert
    offs = counts.cumsum(0).to(torch.int32)

    w_gu_dt = w_gu.to(x.dtype)
    w_dn_dt = w_dn.to(x.dtype)

    if x.device.type == "cuda":
        grouped_mm = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
        if grouped_mm is None:
            raise RuntimeError("moe_grouped_mm needs torch upgrade: native grouped_mm unavailable (+10–16% analytic)")
        if x.dtype != torch.bfloat16 and not torch.is_autocast_enabled():
            raise RuntimeError("moe_grouped_mm requires CUDA bf16/autocast; use moe_fast_compact for fp32")
        # Offsets describe only active rows. Add a sentinel even without overflow;
        # the native contract permits ignored tail rows with unspecified values.
        sorted_x = F.pad(sorted_x.to(torch.bfloat16), (0, 0, 0, 1))
        active = torch.arange(n + 1, device=x.device) < offs[-1]
        h = grouped_mm(sorted_x, w_gu.to(torch.bfloat16), offs=offs)
        h = torch.where(active[:, None], h, 0.0)
        g, u = h.chunk(2, dim=-1)
        act = F.silu(g) * u
        sorted_out = grouped_mm(act, w_dn.to(torch.bfloat16), offs=offs)
        sorted_out = torch.where(active[:, None], sorted_out, 0.0)[:n]
    else:
        # Exact active-only segmented GEMM on CPU/MPS/fp32 (use index_select on perm chunks to avoid MPS slice view backward bug)
        offs_list = [0] + offs.cpu().tolist()
        out_chunks = []
        for ei in range(e):
            s0, s1 = offs_list[ei], offs_list[ei + 1]
            if s1 > s0:
                idx_ei = perm[s0:s1]
                xi = x.index_select(0, idx_ei)
                wgu_i = w_gu_dt[ei].contiguous() if x.device.type == "mps" else w_gu_dt[ei]
                wdn_i = w_dn_dt[ei].contiguous() if x.device.type == "mps" else w_dn_dt[ei]
                hi = xi @ wgu_i
                gi, ui = hi.chunk(2, dim=-1)
                outi = (F.silu(gi) * ui) @ wdn_i
                out_chunks.append(outi)
        active_out = torch.cat(out_chunks, dim=0) if out_chunks else x.new_zeros(0, d)
        if active_out.shape[0] < n:
            sorted_out = torch.cat([active_out, x.new_zeros(n - active_out.shape[0], d)], dim=0)
        else:
            sorted_out = active_out

    # Un-permute back to original token order and apply gate weight + capacity mask
    inv_perm = torch.empty_like(perm)
    inv_perm.scatter_(0, perm, torch.arange(n, device=x.device, dtype=perm.dtype))
    scale = (flat_w.to(sorted_out.dtype) * keep.to(sorted_out.dtype)).unsqueeze(1)
    y = (sorted_out.index_select(0, inv_perm) * scale).to(x.dtype)
    dropped = 1.0 - keep.float().mean()
    return y, dropped


# ---------------------------------------------------------------------------
# 7. Main Patch / Enable Entrypoint (`apply_optimizations`)
# ---------------------------------------------------------------------------

def apply_optimizations(
    model: nn.Module,
    cfg: Any,
    flags: Iterable[str],
    device: Optional[torch.device] = None,
    compile_mode: str = "off",
) -> Dict[str, Any]:
    """Apply opt-in library and kernel optimizations to a T64CSHybrid model instance."""
    flag_set = validate_flags(flags, compile_mode)
    if not flag_set:
        return {}
    if device is None:
        device = next(model.parameters()).device
    if device.type == "cuda" and "sdpa_enable_gqa" in flag_set and not HAS_SDPA_GQA:
        raise ValueError("sdpa_enable_gqa needs torch upgrade (+3–6% analytic); enable_gqa API unavailable")
    if device.type == "cuda" and flag_set.intersection({"moe_grouped_mm", "moe_triton"}):
        if not (hasattr(F, "grouped_mm") or hasattr(torch, "_grouped_mm")):
            raise ValueError("moe_grouped_mm needs torch upgrade (+10–16% analytic); grouped_mm API unavailable")

    from experiments.t64_quality import t64cs_hybrid as H, model as M, engram_v2 as E

    if any(f.startswith("engram_") for f in flag_set) and not isinstance(model.engram, E.EngramV2):
        raise ValueError("Engram optimization flags require an EngramV2 model")
    if "engram_defer_scatter" in flag_set and torch.distributed.is_initialized():
        raise ValueError("engram_defer_scatter requires single-process training")

    ctx: Dict[str, Any] = {
        "flags": sorted(flag_set),
        "sdpa_ctx_fn": make_sdpa_context_fn( list(flag_set), device),
        "loss_fn": build_loss_fn(list(flag_set)),
    }

    # 1. Deferred telemetry & vectorized route_telemetry
    if "defer_telemetry" in flag_set:
        model._defer_telemetry_opt = True
    if "moe_telemetry_log_only" in flag_set:
        model.moe_telemetry_log_only = True
    if "s2_no_sync" in flag_set:
        model.s2_no_sync = True
        model.moe_telemetry_log_only = True

    # 3. QAT fast fake-quantization (Triton on CUDA when qat_fast is set, permutation-free PyTorch fallback)
    fq_2d_fn = M.fake_quantize_tile_int4
    fq_3d_fn = H._fq_stacked
    q15_fast = getattr(model, "qat_scale", "fp32") == "q15" and "qat_fast" in flag_set
    if getattr(model, "qat_scale", "fp32") == "q15":
        fq_2d_fn = model._qat_quantize
        fq_3d_fn = lambda w: H._fq_stacked(w, fq_2d_fn)
        if q15_fast:
            # Qualified against the frozen source and random/boundary tiles.
            # Keep the same per-model telemetry object and dispatch cadence.
            from functools import partial
            from experiments.t64_quality.triton_q15 import triton_fake_quant_tile_q15, triton_fq_stacked_q15
            stats = model._qat_scale_stats
            fq_2d_fn = partial(triton_fake_quant_tile_q15, stats=stats)
            fq_3d_fn = partial(triton_fq_stacked_q15, stats=stats)
            for module in model.modules():
                module._qat_quantize = fq_2d_fn
            ctx["qat_quantizer"] = "triton_q15"
    elif "qat_fast" in flag_set:
        try:
            from experiments.t64_quality.triton_kernels_v1 import triton_fake_quant_tile_int4, triton_fq_stacked_int4
            fq_2d_fn = triton_fake_quant_tile_int4
            fq_3d_fn = triton_fq_stacked_int4
        except ImportError:
            fq_2d_fn = fast_fake_quantize_tile_int4_pytorch
            fq_3d_fn = fast_fq_stacked_pytorch

    use_loop_cache = "qat_loop_cache" in flag_set or "qat_fast" in flag_set
    use_pack_proj = "pack_projections" in flag_set
    use_sdpa_gqa = "sdpa_enable_gqa" in flag_set

    # 4. Patch CoreBlock Shared FFN (loop cache + packed gate_up projection + Triton SwiGLU)
    if use_loop_cache or use_pack_proj or "qat_fast" in flag_set:
        def fused_swiglu_packed(gu: torch.Tensor) -> torch.Tensor:
            g, u = gu.chunk(2, dim=-1)
            return F.silu(g) * u
        if "qat_fast" in flag_set:
            from experiments.t64_quality.triton_kernels_v1 import fused_swiglu_packed
        for blk in model.blocks:
            ffn = blk.shared_ffn
            if not hasattr(ffn, "_orig_forward"):
                ffn._orig_forward = ffn.forward

            def _ffn_fwd(self_ffn, x: torch.Tensor, qat: bool = False) -> torch.Tensor:
                cache: Optional[Dict[str, torch.Tensor]] = getattr(self_ffn, "_step_cache", None)
                q = fq_2d_fn if qat else (lambda w: w)
                if use_pack_proj:
                    if cache is not None and "w_gu" in cache:
                        w_gu, w_dn = cache["w_gu"], cache["w_dn"]
                    else:
                        w_gu = torch.cat([q(self_ffn.gate_proj.weight), q(self_ffn.up_proj.weight)], dim=0)
                        w_dn = q(self_ffn.down_proj.weight)
                        if cache is not None:
                            cache["w_gu"] = w_gu
                            cache["w_dn"] = w_dn
                    gu = F.linear(x, w_gu)
                    act = fused_swiglu_packed(gu)
                    return F.linear(act, w_dn)
                else:
                    if cache is not None and "wg" in cache:
                        wg, wu, wd = cache["wg"], cache["wu"], cache["wd"]
                    else:
                        wg = q(self_ffn.gate_proj.weight)
                        wu = q(self_ffn.up_proj.weight)
                        wd = q(self_ffn.down_proj.weight)
                        if cache is not None:
                            cache["wg"], cache["wu"], cache["wd"] = wg, wu, wd
                    return F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd)

            ffn.forward = _ffn_fwd.__get__(ffn, type(ffn))

    # 5. Patch Attention (SDPA GQA without repeat_interleave, single-tensor RoPE at r>0, loop cache, packed QKV)
    if use_sdpa_gqa or use_loop_cache or use_pack_proj or "qat_fast" in flag_set:
        def _fast_attention(
            attn: nn.Module,
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            qat: bool,
            kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            gate: Optional[nn.Linear] = None,
            mask: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
            b, s, _ = x.shape
            cache: Optional[Dict[str, torch.Tensor]] = getattr(attn, "_step_cache", None)
            q_fn = fq_2d_fn if qat else (lambda w: w)
            if cache is not None and "wq" in cache:
                wq, wo = cache["wq"], cache["wo"]
            else:
                wq = q_fn(attn.q_proj.weight)
                wo = q_fn(attn.o_proj.weight)
                if cache is not None:
                    cache["wq"], cache["wo"] = wq, wo

            if kv is None:
                if use_pack_proj:
                    if cache is not None and "wqkv" in cache:
                        wqkv = cache["wqkv"]
                    else:
                        wk = q_fn(attn.k_proj.weight)
                        wv = q_fn(attn.v_proj.weight)
                        wqkv = torch.cat([wq, wk, wv], dim=0)
                        if cache is not None:
                            cache["wqkv"] = wqkv
                    qkv = F.linear(x, wqkv)
                    q_dim = attn.n_heads * attn.head_dim
                    kv_dim = attn.n_kv_heads * attn.head_dim
                    q_lin, k_lin, v_lin = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
                    q = q_lin.view(b, s, attn.n_heads, attn.head_dim).transpose(1, 2)
                    k = k_lin.view(b, s, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
                    v = v_lin.view(b, s, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
                else:
                    if cache is not None and "wk" in cache:
                        wk, wv = cache["wk"], cache["wv"]
                    else:
                        wk = q_fn(attn.k_proj.weight)
                        wv = q_fn(attn.v_proj.weight)
                        if cache is not None:
                            cache["wk"], cache["wv"] = wk, wv
                    q = F.linear(x, wq).view(b, s, attn.n_heads, attn.head_dim).transpose(1, 2)
                    k = F.linear(x, wk).view(b, s, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
                    v = F.linear(x, wv).view(b, s, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
                q, k = H.apply_rotary_pos_emb(q, k, cos, sin)
            else:
                k, v = kv
                q = F.linear(x, wq).view(b, s, attn.n_heads, attn.head_dim).transpose(1, 2)
                q = apply_rope_single(q, cos, sin)

            rep = attn.num_kv_groups
            # mask (document / sliding window, t64cs_hybrid.attn_mask_for) replaces is_causal when given.
            causal = {"is_causal": True} if mask is None else {"attn_mask": mask}
            if use_sdpa_gqa and HAS_SDPA_GQA and rep > 1 and x.device.type == "cuda":
                out = F.scaled_dot_product_attention(q, k, v, enable_gqa=True, **causal)
            else:
                out = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), **causal
                )
            if gate is not None:
                out = out * torch.sigmoid(gate(x)).transpose(1, 2).unsqueeze(-1)
            out = F.linear(out.transpose(1, 2).contiguous().view(b, s, -1), wo)
            return out, (k, v)

        for blk in model.blocks:
            blk.attn._opt_attention = _fast_attention

    # 6. Patch StreamedExpertPool (moe_fast_compact, moe_grouped_mm, moe_triton + loop cache)
    if any(f in flag_set for f in ("moe_fast_compact", "moe_grouped_mm", "moe_triton", "qat_loop_cache", "qat_fast")):
        for blk in model.blocks:
            if blk.experts is None:
                continue
            pool = blk.experts
            if not hasattr(pool, "_orig_forward"):
                pool._orig_forward = pool.forward
            pool._opt_fq_stacked = fq_3d_fn
            pool._opt_fq_stacked_scale = "q15" if q15_fast else "fp32"

            def _pool_fwd(
                self_pool,
                x: torch.Tensor,
                idx: torch.Tensor,
                weights: torch.Tensor,
                capacity: int,
                qat: bool = False,
                **kwargs,
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                cache = getattr(self_pool, "_step_cache", None)
                if "moe_triton" in flag_set:
                    try:
                        from experiments.t64_quality.triton_kernels_v1 import moe_forward_triton
                        return moe_forward_triton(self_pool, x, idx, weights, capacity, qat, fq_3d_fn, cache)
                    except ImportError:
                        return moe_forward_grouped_mm(self_pool, x, idx, weights, capacity, qat, fq_3d_fn, cache)
                if "moe_grouped_mm" in flag_set:
                    return moe_forward_grouped_mm(self_pool, x, idx, weights, capacity, qat, fq_3d_fn, cache)
                if "moe_fast_compact" in flag_set:
                    return moe_forward_compact(self_pool, x, idx, weights, capacity, qat, fq_3d_fn, cache)
                # QAT flags alone must retain the selected baseline dispatch.
                return self_pool._orig_forward(x, idx, weights, capacity, qat=qat, **kwargs)

            pool.forward = _pool_fwd.__get__(pool, type(pool))

    # 7. Patch EngramV2 (engram_fast + engram_sparse_adam)
    if isinstance(model.engram, E.EngramV2) and any(f.startswith("engram_") or f == "defer_telemetry" for f in flag_set):
        eng = model.engram
        deferred = DeferredEmbeddingGrads() if "engram_defer_scatter" in flag_set else None
        if deferred is not None:
            ctx["flush_grads"] = deferred.flush
        if not hasattr(eng, "_orig_forward"):
            eng._orig_forward = eng.forward

        def _eng_fwd(self_eng, x: torch.Tensor, input_ids: torch.Tensor, left_ctx=None, qat: bool = False):
            from experiments.t64_quality.triton_kernels_v1 import engram_v2_forward_fast
            return engram_v2_forward_fast(
                self_eng, x, input_ids, left_ctx=left_ctx, qat=qat,
                use_inplace_grad=("engram_sparse_adam" in flag_set),
                use_fast_ops=("engram_fast" in flag_set),
                use_vector_hash=("engram_vector_hash" in flag_set or "engram_fast" in flag_set),
                use_pack_proj=("engram_pack_projections" in flag_set or "engram_fast" in flag_set),
                embedding_fn=deferred.embedding if deferred else None,
                defer_touched=False, fq_2d_fn=fq_2d_fn,
            )

        eng.forward = _eng_fwd.__get__(eng, type(eng))

    # 8. Wrap model._forward_impl to manage per-microbatch loop weight caches and deferred telemetry
    if use_loop_cache or "defer_telemetry" in flag_set:
        if not hasattr(model, "_orig_forward_impl"):
            model._orig_forward_impl = model._forward_impl

        def _wrapped_forward_impl(self_m, input_ids, left_ctx, rctx, **kwargs):
            if use_loop_cache:
                for blk in self_m.blocks:
                    blk.attn._step_cache = {}
                    blk.shared_ffn._step_cache = {}
                    if blk.experts is not None:
                        blk.experts._step_cache = {}
            # If defer_telemetry is active and collect_stats is False, suppress rctx.tele population
            saved_moe_tele = self_m.cfg.moe_telemetry
            if "defer_telemetry" in flag_set and not getattr(self_m, "collect_stats", True):
                self_m.cfg.moe_telemetry = False
            try:
                return self_m._orig_forward_impl(input_ids, left_ctx, rctx, **kwargs)
            finally:
                self_m.cfg.moe_telemetry = saved_moe_tele
                if use_loop_cache:
                    for blk in self_m.blocks:
                        blk.attn._step_cache = None
                        blk.shared_ffn._step_cache = None
                        if blk.experts is not None:
                            blk.experts._step_cache = None

        model._forward_impl = _wrapped_forward_impl.__get__(model, type(model))

    return ctx

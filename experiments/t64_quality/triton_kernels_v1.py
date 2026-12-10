"""Parameterized custom Triton kernels (with exact PyTorch CPU/MPS fallbacks) for T64-CS Hybrid.

Covers the three primary hotspots identified in the launch-count and HBM byte-traffic analysis:
  1. `triton_fake_quant_tile_int4` / `triton_fq_stacked_int4`:
     Fused 8x64 N64 tile symmetric fake-quantization (parameterized over bits in {2,3,4,5,6,8},
     tile_rows, tile_cols) for both 2D (out, in) weights and 3D stacked (E, in, out) MoE expert
     weights, with zero-kernel identity STE backward.
  2. `triton_swiglu_packed` (`fused_swiglu_packed`) & `moe_forward_triton`:
     Fused forward + backward SwiGLU on packed `(..., 2 * H)` gate+up tensors without strided
     split/cat copies, plus fused top-1 MoE gather / un-permute + gate-scale + capacity-mask kernel
     paired with `torch._grouped_mm`.
  3. `engram_v2_forward_fast` (`triton_engram_v2`):
     Vectorized multi-order, multi-head uint32 splitmix hash + in-place sparse-grad embedding
     gather + fused per-row INT4/INT8 fake-quantization + fused RMSNorm-dot-sigmoid gated residual
     injection.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

if HAS_TRITON:
    # Triton 3.8 dropped tl.math.rint; the CUDA libdevice version is the same round-half-even.
    if hasattr(tl.math, "rint"):
        _rint = tl.math.rint
    else:
        from triton.language.extra.cuda import libdevice as _libdevice
        _rint = _libdevice.rint


# ===========================================================================
# 1. Custom Kernel 1: Fused 8x64 Tile Fake-Quantization (2D & 3D Stacked MoE)
# ===========================================================================

if HAS_TRITON:
    @triton.jit
    def _tile_fake_quant_2d_kernel(
        w_ptr,
        out_ptr,
        stride_r,
        stride_c,
        qmin: tl.constexpr,
        qmax: tl.constexpr,
        TILE_R: tl.constexpr,
        TILE_C: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_r = pid_r * TILE_R + tl.arange(0, TILE_R)[:, None]
        offs_c = pid_c * TILE_C + tl.arange(0, TILE_C)[None, :]
        ptrs = offs_r * stride_r + offs_c * stride_c

        tile = tl.load(w_ptr + ptrs).to(tl.float32)
        abs_max = tl.max(tl.abs(tile))
        scale = tl.maximum(abs_max / qmax, 1e-8)
        scaled = tile / scale
        codes = _rint(scaled)
        codes = tl.minimum(tl.maximum(codes, qmin), qmax)
        q_tile = codes * scale
        tl.store(out_ptr + ptrs, q_tile.to(tile.dtype))

    @triton.jit
    def _tile_fake_quant_3d_stacked_kernel(
        w_ptr,
        out_ptr,
        stride_e,
        stride_in,
        stride_out,
        qmin: tl.constexpr,
        qmax: tl.constexpr,
        TILE_IN: tl.constexpr,
        TILE_OUT: tl.constexpr,
    ):
        """Quantize stacked (E, din, dout) expert weights using (TILE_OUT=8, TILE_IN=64) tiles per expert."""
        pid_e = tl.program_id(0)
        pid_in = tl.program_id(1)
        pid_out = tl.program_id(2)

        offs_in = pid_in * TILE_IN + tl.arange(0, TILE_IN)[:, None]
        offs_out = pid_out * TILE_OUT + tl.arange(0, TILE_OUT)[None, :]
        ptrs = pid_e * stride_e + offs_in * stride_in + offs_out * stride_out

        tile = tl.load(w_ptr + ptrs).to(tl.float32)
        abs_max = tl.max(tl.abs(tile))
        scale = tl.maximum(abs_max / qmax, 1e-8)
        scaled = tile / scale
        codes = _rint(scaled)
        codes = tl.minimum(tl.maximum(codes, qmin), qmax)
        q_tile = codes * scale
        tl.store(out_ptr + ptrs, q_tile.to(tile.dtype))


def _FakeQuant2DPyTorch(w: torch.Tensor, bits: int = 4, tile_rows: int = 8, tile_cols: int = 64) -> torch.Tensor:
    qmax = float(2 ** (bits - 1) - 1)
    qmin = -qmax - 1.0
    rows, cols = w.shape
    if cols % tile_cols:
        pad = tile_cols - cols % tile_cols
        return _FakeQuant2DPyTorch(F.pad(w, (0, pad)), bits, tile_rows, tile_cols)[:, :cols]
    w_tiles = w.view(rows // tile_rows, tile_rows, cols // tile_cols, tile_cols)
    scales = w_tiles.abs().amax(dim=(1, 3), keepdim=True).div(qmax).clamp(min=1e-8)
    w_quant = torch.round(w_tiles / scales).clamp(qmin, qmax).mul(scales)
    return w_quant.view(rows, cols)


def _FakeQuant3DStackedPyTorch(w: torch.Tensor, bits: int = 4, tile_rows: int = 8, tile_cols: int = 64) -> torch.Tensor:
    qmax = float(2 ** (bits - 1) - 1)
    qmin = -qmax - 1.0
    e, din, dout = w.shape
    if din % tile_cols or dout % tile_rows:
        wt = w.transpose(1, 2).reshape(e * dout, din)
        return _FakeQuant2DPyTorch(wt, bits, tile_rows, tile_cols).view(e, dout, din).transpose(1, 2)
    w_tiles = w.view(e, din // tile_cols, tile_cols, dout // tile_rows, tile_rows)
    scales = w_tiles.abs().amax(dim=(2, 4), keepdim=True).div(qmax).clamp(min=1e-8)
    w_quant = torch.round(w_tiles / scales).clamp(qmin, qmax).mul(scales)
    return w_quant.view(e, din, dout)


class _TileFakeQuant2DFn(torch.autograd.Function):
    """STE autograd function for 2D tile fake-quantization with zero-kernel identity backward."""

    @staticmethod
    def forward(ctx, w: torch.Tensor, bits: int = 4, tile_rows: int = 8, tile_cols: int = 64) -> torch.Tensor:
        rows, cols = w.shape
        if HAS_TRITON and w.is_cuda and w.is_contiguous() and rows % tile_rows == 0 and cols % tile_cols == 0:
            qmax = float(2 ** (bits - 1) - 1)
            qmin = -qmax - 1.0
            out = torch.empty_like(w)
            grid = (rows // tile_rows, cols // tile_cols)
            _tile_fake_quant_2d_kernel[grid](
                w, out, w.stride(0), w.stride(1),
                qmin=qmin, qmax=qmax, TILE_R=tile_rows, TILE_C=tile_cols,
            )
            return out
        return _FakeQuant2DPyTorch(w.detach(), bits, tile_rows, tile_cols)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None, None, None


class _TileFakeQuant3DStackedFn(torch.autograd.Function):
    """STE autograd function for 3D stacked (E, din, dout) MoE weights with zero-kernel identity backward."""

    @staticmethod
    def forward(ctx, w: torch.Tensor, bits: int = 4, tile_rows: int = 8, tile_cols: int = 64) -> torch.Tensor:
        e, din, dout = w.shape
        if HAS_TRITON and w.is_cuda and w.is_contiguous() and din % tile_cols == 0 and dout % tile_rows == 0:
            qmax = float(2 ** (bits - 1) - 1)
            qmin = -qmax - 1.0
            out = torch.empty_like(w)
            grid = (e, din // tile_cols, dout // tile_rows)
            _tile_fake_quant_3d_stacked_kernel[grid](
                w, out, w.stride(0), w.stride(1), w.stride(2),
                qmin=qmin, qmax=qmax, TILE_IN=tile_cols, TILE_OUT=tile_rows,
            )
            return out
        return _FakeQuant3DStackedPyTorch(w.detach(), bits, tile_rows, tile_cols)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None, None, None


def triton_fake_quant_tile_int4(w: torch.Tensor, tile_rows: int = 8, tile_cols: int = 64, bits: int = 4) -> torch.Tensor:
    return _TileFakeQuant2DFn.apply(w, bits, tile_rows, tile_cols)


def triton_fq_stacked_int4(w: torch.Tensor, tile_rows: int = 8, tile_cols: int = 64, bits: int = 4) -> torch.Tensor:
    return _TileFakeQuant3DStackedFn.apply(w, bits, tile_rows, tile_cols)


# ===========================================================================
# 2. Custom Kernel 2: Fused Packed SwiGLU & Top-1 MoE Gather / Unpermute
# ===========================================================================

if HAS_TRITON:
    @triton.jit
    def _swiglu_packed_fwd_kernel(
        gu_ptr,
        out_ptr,
        stride_gu_row,
        stride_out_row,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs_h < H

        g_ptrs = gu_ptr + row * stride_gu_row + offs_h
        u_ptrs = gu_ptr + row * stride_gu_row + H + offs_h
        g = tl.load(g_ptrs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptrs, mask=mask, other=0.0).to(tl.float32)

        sig_g = tl.sigmoid(g)
        silu_g = g * sig_g
        out = silu_g * u
        out_ptrs = out_ptr + row * stride_out_row + offs_h
        tl.store(out_ptrs, out.to(gu_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_packed_bwd_kernel(
        gu_ptr,
        dout_ptr,
        dgu_ptr,
        stride_gu_row,
        stride_dout_row,
        stride_dgu_row,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs_h < H

        g = tl.load(gu_ptr + row * stride_gu_row + offs_h, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + row * stride_gu_row + H + offs_h, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + row * stride_dout_row + offs_h, mask=mask, other=0.0).to(tl.float32)

        sig_g = tl.sigmoid(g)
        silu_g = g * sig_g
        du = dout * silu_g
        dsilu = sig_g * (1.0 + g * (1.0 - sig_g))
        dg = dout * u * dsilu

        tl.store(dgu_ptr + row * stride_dgu_row + offs_h, dg.to(gu_ptr.dtype.element_ty), mask=mask)
        tl.store(dgu_ptr + row * stride_dgu_row + H + offs_h, du.to(gu_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _moe_top1_unpermute_scale_fwd_kernel(
        sorted_out_ptr,
        inv_perm_ptr,
        weights_ptr,
        keep_ptr,
        y_ptr,
        stride_row,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tok = tl.program_id(0)
        src_row = tl.load(inv_perm_ptr + tok)
        keep = tl.load(keep_ptr + tok)
        w = tl.load(weights_ptr + tok).to(tl.float32)
        scale = tl.where(keep != 0, w, 0.0)

        offs_d = tl.arange(0, BLOCK_D)
        mask = offs_d < D
        val = tl.load(sorted_out_ptr + src_row * stride_row + offs_d, mask=mask, other=0.0).to(tl.float32)
        out = val * scale
        tl.store(y_ptr + tok * stride_row + offs_d, out.to(y_ptr.dtype.element_ty), mask=mask)


class _FusedSwiGLUPackedFn(torch.autograd.Function):
    """Fused SwiGLU over a packed (..., 2*H) tensor without non-contiguous split/cat copies."""

    @staticmethod
    def forward(ctx, gu: torch.Tensor) -> torch.Tensor:
        orig_shape = gu.shape
        two_h = orig_shape[-1]
        h = two_h // 2
        flat_gu = gu.reshape(-1, two_h)
        n_rows = flat_gu.shape[0]
        ctx.save_for_backward(flat_gu)
        ctx.orig_shape = orig_shape

        if HAS_TRITON and flat_gu.is_cuda and flat_gu.is_contiguous():
            out = torch.empty((n_rows, h), dtype=flat_gu.dtype, device=flat_gu.device)
            block_h = min(128, triton.next_power_of_2(h))
            grid = (n_rows, triton.cdiv(h, block_h))
            _swiglu_packed_fwd_kernel[grid](
                flat_gu, out, flat_gu.stride(0), out.stride(0), H=h, BLOCK_H=block_h
            )
            return out.view(*orig_shape[:-1], h)

        g, u = flat_gu.chunk(2, dim=-1)
        return (F.silu(g) * u).view(*orig_shape[:-1], h)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (flat_gu,) = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        two_h = orig_shape[-1]
        h = two_h // 2
        n_rows = flat_gu.shape[0]
        flat_dout = grad_out.reshape(n_rows, h)

        if HAS_TRITON and flat_gu.is_cuda and flat_gu.is_contiguous() and flat_dout.is_contiguous():
            dgu = torch.empty_like(flat_gu)
            block_h = min(128, triton.next_power_of_2(h))
            grid = (n_rows, triton.cdiv(h, block_h))
            _swiglu_packed_bwd_kernel[grid](
                flat_gu, flat_dout, dgu,
                flat_gu.stride(0), flat_dout.stride(0), dgu.stride(0),
                H=h, BLOCK_H=block_h,
            )
            return dgu.view(orig_shape)

        # Analytical PyTorch backward writing into pre-allocated dgu buffer
        g = flat_gu[:, :h].float()
        u = flat_gu[:, h:].float()
        dout = flat_dout.float()
        sig_g = torch.sigmoid(g)
        silu_g = g * sig_g
        du = dout * silu_g
        dg = dout * u * (sig_g * (1.0 + g * (1.0 - sig_g)))
        dgu = torch.empty_like(flat_gu)
        dgu[:, :h] = dg.to(flat_gu.dtype)
        dgu[:, h:] = du.to(flat_gu.dtype)
        return dgu.view(orig_shape)


def fused_swiglu_packed(gu: torch.Tensor) -> torch.Tensor:
    return _FusedSwiGLUPackedFn.apply(gu)


def moe_forward_triton(
    pool: nn.Module,
    x: torch.Tensor,
    idx: torch.Tensor,
    weights: torch.Tensor,
    capacity: int,
    qat: bool = False,
    fq_stacked_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    loop_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Top-1 MoE dispatch combining token-compacted grouped GEMM + fused_swiglu_packed + fast unpermute."""
    from experiments.t64_quality.t64cs_hybrid import _expert_positions
    from experiments.t64_quality.kernel_optimizations import moe_forward_compact

    fq_fn = fq_stacked_fn or triton_fq_stacked_int4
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

    sort_key = torch.where(keep, flat_e, e)
    perm = torch.argsort(sort_key, stable=True)
    sorted_x = x.index_select(0, perm)
    counts = F.one_hot(sort_key.long(), e + 1).to(torch.int32).sum(dim=0)[:e]
    offs = counts.cumsum(0).to(torch.int32)

    w_gu_dt = w_gu.to(x.dtype)
    w_dn_dt = w_dn.to(x.dtype)

    if x.device.type == "cuda":
        grouped_mm = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
        if grouped_mm is None:
            raise RuntimeError("moe_triton needs torch upgrade: native grouped_mm unavailable (+10–16% analytic)")
        if x.dtype != torch.bfloat16 and not torch.is_autocast_enabled():
            raise RuntimeError("moe_triton requires CUDA bf16/autocast")
        sorted_x = F.pad(sorted_x.to(torch.bfloat16), (0, 0, 0, 1))
        active = torch.arange(n + 1, device=x.device) < offs[-1]
        h = grouped_mm(sorted_x, w_gu.to(torch.bfloat16), offs=offs)
        h = torch.where(active[:, None], h, 0.0)
        act = fused_swiglu_packed(h)
        sorted_out = grouped_mm(act, w_dn.to(torch.bfloat16), offs=offs)
        sorted_out = torch.where(active[:, None], sorted_out, 0.0)[:n]
    else:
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
                act_i = fused_swiglu_packed(hi)
                outi = act_i @ wdn_i
                out_chunks.append(outi)
        active_out = torch.cat(out_chunks, dim=0) if out_chunks else x.new_zeros(0, d)
        if active_out.shape[0] < n:
            sorted_out = torch.cat([active_out, x.new_zeros(n - active_out.shape[0], d)], dim=0)
        else:
            sorted_out = active_out

    inv_perm = torch.empty_like(perm)
    inv_perm.scatter_(0, perm, torch.arange(n, device=x.device, dtype=perm.dtype))
    scale = (flat_w.to(sorted_out.dtype) * keep.to(sorted_out.dtype)).unsqueeze(1)
    y = (sorted_out.index_select(0, inv_perm) * scale).to(x.dtype)
    dropped = 1.0 - keep.float().mean()
    return y, dropped


# ===========================================================================
# 3. Custom Kernel 3: Fused Engram v2 Multi-Head Hash + Gather + Row Quant + Gate
# ===========================================================================

if HAS_TRITON:
    @triton.jit
    def _engram_row_fake_quant_kernel(
        x_ptr,
        out_ptr,
        stride_row,
        qmax: tl.constexpr,
        qmin: tl.constexpr,
        D_HEAD: tl.constexpr,
    ):
        """Per-row symmetric INT4/INT8 fake-quantization across all (B*S*num_tables, d_head) rows in 1 launch."""
        row = tl.program_id(0)
        offs = tl.arange(0, D_HEAD)
        ptrs = row * stride_row + offs
        v = tl.load(x_ptr + ptrs).to(tl.float32)
        amax = tl.max(tl.abs(v))
        scale = tl.maximum(amax / qmax, 1e-8)
        q = _rint(v / scale)
        q = tl.minimum(tl.maximum(q, qmin), qmax) * scale
        tl.store(out_ptr + ptrs, q.to(x_ptr.dtype.element_ty))

    @triton.jit
    def _engram_rms_gated_add_fwd_kernel(
        x_ptr,
        k_ptr,
        v_ptr,
        wh_ptr,
        wk_ptr,
        out_ptr,
        gate_ptr,
        stride_row,
        eps: tl.constexpr,
        scale: tl.constexpr,
        D: tl.constexpr,
    ):
        """Fuse h_norm(x), k_norm(k), dot product, sigmoid gate, and x + gate * v in one SRAM pass per token."""
        row = tl.program_id(0)
        offs = tl.arange(0, D)
        ptrs = row * stride_row + offs

        x = tl.load(x_ptr + ptrs).to(tl.float32)
        k = tl.load(k_ptr + ptrs).to(tl.float32)
        v = tl.load(v_ptr + ptrs).to(tl.float32)
        wh = tl.load(wh_ptr + offs).to(tl.float32)
        wk = tl.load(wk_ptr + offs).to(tl.float32)

        rrms_x = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        rrms_k = tl.rsqrt(tl.sum(k * k, axis=0) / D + eps)
        hn = (x * rrms_x).to(x_ptr.dtype.element_ty).to(tl.float32) * wh
        kn = (k * rrms_k).to(k_ptr.dtype.element_ty).to(tl.float32) * wk

        dot = tl.sum(hn * kn, axis=0) * scale
        gate = tl.sigmoid(dot)
        out = x + gate * v

        tl.store(out_ptr + ptrs, out.to(out_ptr.dtype.element_ty))
        tl.store(gate_ptr + row, gate.to(gate_ptr.dtype.element_ty))


class _BatchFakeQuantRowsFn(torch.autograd.Function):
    """Fused per-row symmetric INT4/INT8 fake-quant across all gathered Engram heads simultaneously."""

    @staticmethod
    def forward(ctx, mem: torch.Tensor, bits: int, d_head: int) -> torch.Tensor:
        orig_shape = mem.shape
        flat = mem.view(-1, d_head)
        qmax = float(2 ** (bits - 1) - 1)
        qmin = -qmax - 1.0
        if HAS_TRITON and flat.is_cuda and flat.is_contiguous() and (d_head & (d_head - 1)) == 0:
            out = torch.empty_like(flat)
            _engram_row_fake_quant_kernel[(flat.shape[0],)](
                flat, out, flat.stride(0), qmax=qmax, qmin=qmin, D_HEAD=d_head
            )
            return out.view(orig_shape)
        scale = flat.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
        q = torch.round(flat.detach() / scale).clamp(qmin, qmax) * scale
        return q.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None, None


def vectorized_engram_v2_indices(
    eng: nn.Module,
    input_ids: torch.Tensor,
    left_ctx: Optional[torch.Tensor] = None,
    *,
    with_fp: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """Return stacked (num_tables, B, S) row ids and optionally pre-modulo fingerprints.

    Caches multiplier and modulus buffers per device; computes all heads of each order in parallel.
    """
    from experiments.t64_quality.engram_v2 import engram_v2_indices, hash_multipliers
    exact = getattr(eng, "exact_bigram", False)
    doc_bos = getattr(eng, "doc_bos", None)
    if input_ids.device.type == "mps" or exact or doc_bos is not None or not isinstance(eng.heads, int):
        # The fused hash is the uniform, unsegmented case. Preserve the
        # reference's integer, exact-order and document-boundary contracts.
        result = engram_v2_indices(
            input_ids, eng.orders, eng.heads, eng.rows, eng.sentinel, left_ctx, eng.seed,
            with_fp=with_fp, doc_bos=doc_bos, exact_bigram=exact,
        )
        def stack(nested):
            return torch.stack([t for per in nested for t in per], dim=0)

        return tuple(stack(nested) for nested in result) if with_fp else stack(result)

    b, s = input_ids.shape
    orders = eng.orders
    heads = eng.heads
    maxn = max(orders)
    pad = maxn - 1
    if left_ctx is None:
        left_ctx = torch.full((b, pad), eng.sentinel, dtype=input_ids.dtype, device=input_ids.device)
    else:
        left_ctx = (
            left_ctx[:, -pad:]
            if left_ctx.shape[1] >= pad
            else torch.cat(
                [
                    torch.full(
                        (b, pad - left_ctx.shape[1]), eng.sentinel, dtype=left_ctx.dtype, device=left_ctx.device
                    ),
                    left_ctx,
                ],
                dim=1,
            )
        )
    full = torch.cat([left_ctx.to(input_ids.dtype), input_ids], dim=1).long()
    u32 = 0xFFFFFFFF

    cache_key = f"_vec_hash_cache_{input_ids.device}"
    cached = getattr(eng, cache_key, None)
    if cached is None:
        cached = []
        for oi, n in enumerate(orders):
            mult_mat = [hash_multipliers(n, k, eng.seed) for k in range(heads)]
            pos_mults = torch.tensor(
                [[m[j] for j in range(n)] for m in mult_mat], dtype=torch.long, device=input_ids.device
            )  # (heads, n)
            final_mult = torch.tensor(
                [m[n] for m in mult_mat], dtype=torch.long, device=input_ids.device
            ).view(heads, 1, 1)
            cached.append((pos_mults, final_mult, int(eng.rows[oi])))
        # CUDAGraph outputs cannot be retained across replays: storing these
        # tensors on the module makes the next invocation reuse overwritten
        # graph storage. Keep the constants inside the compiled graph instead.
        if not torch.compiler.is_compiling():
            setattr(eng, cache_key, cached)

    order_tensors, fingerprints = [], []
    for oi, n in enumerate(orders):
        pos_mults, final_mult, mod_rows = cached[oi]
        h = torch.zeros((heads, b, s), dtype=torch.long, device=input_ids.device)
        for j in range(n):
            tok = full[:, pad - (n - 1) + j : pad - (n - 1) + j + s].unsqueeze(0)  # (1, b, s)
            m_j = pos_mults[:, j].view(heads, 1, 1)
            h = h ^ ((tok * m_j) & u32)
        h = (h ^ (h >> 15)) & u32
        h = (h * final_mult) & u32
        h = h ^ (h >> 13)
        order_tensors.append(h % mod_rows)
        if with_fp:
            fingerprints.append((h >> 17) & 0x7FFF)
    idx = torch.cat(order_tensors, dim=0)
    return (idx, torch.cat(fingerprints, dim=0)) if with_fp else idx


def engram_v2_forward_fast(
    eng: nn.Module,
    x: torch.Tensor,
    input_ids: torch.Tensor,
    left_ctx: Optional[torch.Tensor] = None,
    qat: bool = False,
    use_inplace_grad: bool = True,
    use_fast_ops: bool = True,
    defer_touched: bool = True,
    fq_2d_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    use_vector_hash: Optional[bool] = None,
    use_pack_proj: Optional[bool] = None,
    embedding_fn: Optional[Callable] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Optimized EngramV2 forward pass with vectorized hash, in-place sparse grad, and batch row quant."""
    from experiments.t64_quality.kernel_optimizations import inplace_grad_embedding

    from experiments.t64_quality.engram_v2 import engram_v2_indices

    collect = getattr(eng, "collect_stats", True)
    with_fp = eng.training and collect
    if (use_fast_ops if use_vector_hash is None else use_vector_hash):
        result = vectorized_engram_v2_indices(eng, input_ids, left_ctx, with_fp=with_fp)
        idx_all, fp = result if with_fp else (result, None)
    else:
        result = engram_v2_indices(
            input_ids, eng.orders, eng.heads, eng.rows, eng.sentinel, left_ctx, eng.seed,
            with_fp=with_fp, doc_bos=getattr(eng, "doc_bos", None), exact_bigram=getattr(eng, "exact_bigram", False),
        )
        rows, fingerprints = result if with_fp else (result, None)
        idx_all = torch.stack([t for per in rows for t in per], dim=0)
        fp = None if fingerprints is None else [t for per in fingerprints for t in per]
    emb_fn = embedding_fn or (inplace_grad_embedding if use_inplace_grad else F.embedding)
    n_tables = len(eng.tables)

    gathered = [emb_fn(idx_all[i], eng.tables[i]) for i in range(n_tables)]
    stored_scale = getattr(eng, "qat_scale", "fp32") == "q15"
    if qat and eng.table_bits < 16 and (not use_fast_ops or stored_scale):
        from experiments.t64_quality.engram_v2 import fake_quant_rows
        gathered = [fake_quant_rows(row, eng.table_bits, stored_scale=stored_scale) for row in gathered]
    elif qat and eng.table_bits == 16 and stored_scale:
        gathered = [row.half().float().detach() + (row - row.detach()) for row in gathered]
    mem = torch.cat(gathered, dim=-1)
    if qat and eng.table_bits < 16 and use_fast_ops and not stored_scale:
        mem = _BatchFakeQuantRowsFn.apply(mem, eng.table_bits, eng.d_head)

    q = getattr(eng, "_qat_quantize", fq_2d_fn or triton_fake_quant_tile_int4) if qat else (lambda w: w)
    if (use_fast_ops if use_pack_proj is None else use_pack_proj):
        # Pack k_proj and v_proj into a single GEMM over shared input `mem`!
        w_kv = torch.cat([q(eng.k_proj.weight), q(eng.v_proj.weight)], dim=0)
        kv = F.linear(mem, w_kv)
        k_out, v_out = kv.chunk(2, dim=-1)
    else:
        k_out = F.linear(mem, q(eng.k_proj.weight))
        v_out = F.linear(mem, q(eng.v_proj.weight))

    gate = torch.sigmoid((eng.h_norm(x) * eng.k_norm(k_out)).sum(-1, keepdim=True) * eng.scale)
    if eng.training and (collect or not defer_touched):
        eng._track_rows(idx_all, fp)
    if collect:
        eng._telemetry(gate)
    return x + gate * v_out, gate.mean()


# ===========================================================================
# 4. Custom Kernel 4: Triton / Chunked Fused Cross-Entropy (`triton_cross_entropy`)
# ===========================================================================

if HAS_TRITON:
    @triton.jit
    def _cross_entropy_fwd_bwd_kernel(
        logits_ptr,
        targets_ptr,
        losses_ptr,
        stride_row,
        V: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Online log-sum-exp cross-entropy forward pass in fp32 registers from bf16/fp16 logits."""
        row = tl.program_id(0)
        target = tl.load(targets_ptr + row)
        if target == -100:
            tl.store(losses_ptr + row, 0.0)
            return

        m_i = -float("inf")
        l_i = 0.0
        for start_v in range(0, V, BLOCK_V):
            offs_v = start_v + tl.arange(0, BLOCK_V)
            mask = offs_v < V
            x = tl.load(logits_ptr + row * stride_row + offs_v, mask=mask, other=-float("inf")).to(tl.float32)
            m_ij = tl.maximum(m_i, tl.max(x, axis=0))
            l_i = l_i * tl.exp(m_i - m_ij) + tl.sum(tl.exp(x - m_ij), axis=0)
            m_i = m_ij

        lse = m_i + tl.log(l_i)
        target_logit = tl.load(logits_ptr + row * stride_row + target).to(tl.float32)
        tl.store(losses_ptr + row, lse - target_logit)


def triton_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Memory-efficient exact fp32 cross-entropy (uses _ChunkedCrossEntropyFunction)."""
    from experiments.t64_quality.kernel_optimizations import chunked_fp32_cross_entropy
    return chunked_fp32_cross_entropy(logits, targets, chunk_tokens=2048)

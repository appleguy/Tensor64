"""Opt-in stored-Q15 tile quantization; the legacy FP32 kernels are untouched.

The output is FP32, as in model.fake_quantize_tile_int4(scale_mode="q15"),
including for BF16 inputs. Codes use the unrounded source scale. Optional
telemetry records the same per-evaluation clamp counts as the shared helper.
"""
from __future__ import annotations

import torch

from experiments.t64_quality.model import fake_quantize_tile_int4
from experiments.t64_quality import triton_kernels_v1 as kernels

HAS_TRITON = kernels.HAS_TRITON
if HAS_TRITON:
    triton, tl, _rint = kernels.triton, kernels.tl, kernels._rint

    @triton.jit
    def _quantize_q15(tile):
        # PyTorch's FP32 tensor/scalar division uses the FP32 reciprocal.
        source_scale = tl.maximum(tl.max(tl.abs(tile)) * (1.0 / 7.0), 1e-8)
        codes = tl.minimum(tl.maximum(_rint(tl.div_rn(tile, source_scale)), -8.0), 7.0)
        rounded = _rint(source_scale * 32768.0)
        stored = tl.minimum(tl.maximum(rounded, 1.0), 32767.0) * (1.0 / 32768.0)
        # The helper's cancellation-free STE adds +0, canonicalizing zero signs.
        return tl.where(codes == 0, 0.0, codes * stored), rounded

    @triton.jit
    def _q15_2d(w, out, rounded_out, stride_r, stride_c, COLS: tl.constexpr,
                TR: tl.constexpr, TC: tl.constexpr, RECORD: tl.constexpr):
        pr, pc = tl.program_id(0), tl.program_id(1)
        rr = pr * TR + tl.arange(0, TR)[:, None]
        cc = pc * TC + tl.arange(0, TC)[None, :]
        tile = tl.load(w + rr * stride_r + cc * stride_c, cc < COLS, 0).to(tl.float32)
        quantized, rounded = _quantize_q15(tile)
        tl.store(out + rr * COLS + cc, quantized, cc < COLS)
        if RECORD:
            tl.store(rounded_out + pr * tl.cdiv(COLS, TC) + pc, rounded)

    @triton.jit
    def _q15_3d(w, out, rounded_out, se, si, so, DIN: tl.constexpr, DOUT: tl.constexpr,
                TR: tl.constexpr, TC: tl.constexpr, RECORD: tl.constexpr):
        pe, pi, po = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        ii = pi * TC + tl.arange(0, TC)[:, None]
        oo = po * TR + tl.arange(0, TR)[None, :]
        tile = tl.load(w + pe * se + ii * si + oo * so, ii < DIN, 0).to(tl.float32)
        quantized, rounded = _quantize_q15(tile)
        tl.store(out + pe * DIN * DOUT + ii * DOUT + oo, quantized, ii < DIN)
        if RECORD:
            index = (pe * tl.cdiv(DIN, TC) + pi) * (DOUT // TR) + po
            tl.store(rounded_out + index, rounded)


def _record_buffer(w, out, count, stats):
    record = stats is not None and stats.enabled
    return (torch.empty(count, device=w.device, dtype=torch.float32) if record else out), record


class _Q15TileFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, tile_rows, tile_cols, stats, stacked):
        ctx.input_dtype = w.dtype
        out = torch.empty(w.shape, dtype=torch.float32, device=w.device)
        if stacked:
            e, din, dout = w.shape
            grid = (e, kernels.triton.cdiv(din, tile_cols), dout // tile_rows)
            count = grid[0] * grid[1] * grid[2]
            rounded, record = _record_buffer(w, out, count, stats)
            _q15_3d[grid](w, out, rounded, *w.stride(), DIN=din, DOUT=dout,
                         TR=tile_rows, TC=tile_cols, RECORD=record, enable_fp_fusion=False)
        else:
            rows, cols = w.shape
            grid = (rows // tile_rows, kernels.triton.cdiv(cols, tile_cols))
            rounded, record = _record_buffer(w, out, grid[0] * grid[1], stats)
            _q15_2d[grid](w, out, rounded, *w.stride(), COLS=cols,
                         TR=tile_rows, TC=tile_cols, RECORD=record, enable_fp_fusion=False)
        if record:
            stats.record(rounded)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.to(ctx.input_dtype), None, None, None, None


def _supported(w, tile_rows, tile_cols):
    return (HAS_TRITON and w.is_cuda and tile_rows > 0 and tile_cols > 0
            and tile_rows & (tile_rows - 1) == 0 and tile_cols & (tile_cols - 1) == 0)


def triton_fake_quant_tile_q15(w, tile_rows=8, tile_cols=64, *, stats=None):
    """Shared-helper-compatible Q15 2D forward and identity STE."""
    if _supported(w, tile_rows, tile_cols) and w.shape[0] % tile_rows == 0:
        return _Q15TileFn.apply(w, tile_rows, tile_cols, stats, False)
    return fake_quantize_tile_int4(w, tile_rows, tile_cols, scale_mode="q15", stats=stats)


def triton_fq_stacked_q15(w, tile_rows=8, tile_cols=64, *, stats=None):
    """Q15 on (E, din, dout), matching per-expert (dout, din) tiles."""
    if _supported(w, tile_rows, tile_cols) and w.shape[2] % tile_rows == 0:
        return _Q15TileFn.apply(w, tile_rows, tile_cols, stats, True)
    e, din, dout = w.shape
    wt = w.transpose(1, 2).reshape(e * dout, din)
    return triton_fake_quant_tile_q15(wt, tile_rows, tile_cols, stats=stats).view(e, dout, din).transpose(1, 2)

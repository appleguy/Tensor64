"""Opt-in single-node INT4 tile fake-quant for the D640 trainer (``--qat-fused``; default OFF).

Reference (``model.fake_quantize_tile_int4``) is recorded by autograd as ~12 elementwise/layout ops per weight
(abs/amax/div/clamp/round/clamp/mul, a permute+contiguous copy, the STE add/sub, ``.float()``), each with saved
intermediates and its own backward node (the permute copy backward, the detach/sub/add chain...).  The result is
a straight-through estimator, so the backward is the identity.  This module computes the same forward under
``no_grad`` without the permute (tiles are addressed as a ``(R/8, 8, C/64, 64)`` view and reduced over dims 1,3)
inside one ``torch.autograd.Function`` whose backward is a single dtype cast of the incoming gradient.  Nothing is
saved for backward, so activation memory and backward launches for QAT weights drop.

Math is unchanged: same codes (selected against the unrounded FP32 scale), same Q0.15 scale rule/telemetry
(``qat_scales.q15_tile_scale``), same fp32 STE forward value ``w + (wq - w)``, same partial-column zero padding.
CPU-verified only (tests/test_qat_fused.py); GPU throughput is NOT measured here.
"""
from functools import partial

import torch
import torch.nn.functional as F

TILE_ROWS, TILE_COLS = 8, 64


def _tiles_forward(w: torch.Tensor, scale_mode: str, stats) -> torch.Tensor:
    rows, cols = w.shape
    pad = (-cols) % TILE_COLS
    src = w.float() if scale_mode == "q15" else w
    if pad:
        src = F.pad(src, (0, pad))
    t = src.view(rows // TILE_ROWS, TILE_ROWS, src.shape[1] // TILE_COLS, TILE_COLS)
    scales = torch.clamp(t.abs().amax(dim=(1, 3), keepdim=True) / 7.0, min=1e-8)
    codes = torch.clamp(torch.round(t / scales), -8.0, 7.0)
    if scale_mode == "q15":
        from experiments.t64_quality.qat_scales import q15_tile_scale
        out = codes * q15_tile_scale(scales, stats=stats)
    else:
        out = t + (codes * scales - t)  # same value expression as the reference STE forward
    out = out.reshape(rows, src.shape[1])
    return out[:, :cols] if pad else out


class _FusedTileQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, scale_mode, stats):
        ctx.in_dtype = w.dtype
        return _tiles_forward(w.detach(), scale_mode, stats).contiguous()

    @staticmethod
    def backward(ctx, grad):  # straight-through: identity (reference's .float() backward casts back too)
        return grad.to(ctx.in_dtype), None, None


def fused_fake_quantize_tile_int4(w: torch.Tensor, tile_rows: int = TILE_ROWS, tile_cols: int = TILE_COLS,
                                  *, scale_mode: str = "fp32", stats=None) -> torch.Tensor:
    if scale_mode not in ("fp32", "q15"):
        raise ValueError("scale_mode must be fp32 or q15")
    if (tile_rows, tile_cols) != (TILE_ROWS, TILE_COLS):
        raise ValueError("fused QAT supports only 8x64 tiles")
    if w.dim() != 2:
        raise ValueError("fused QAT expects a 2D weight")
    assert w.shape[0] % TILE_ROWS == 0, f"rows {w.shape[0]} not divisible by tile_rows {TILE_ROWS}"
    return _FusedTileQuant.apply(w, scale_mode, stats)


def enable(model, scale_mode: str, qat_bits: int = 4) -> None:
    """Route every QAT call site of ``model`` (T64CSHybrid) through the fused quantizer."""
    if scale_mode not in ("fp32", "q15"):
        raise ValueError("qat_scale must be fp32 or q15")
    if qat_bits != 4:
        raise ValueError("--qat-fused requires --qat-bits 4")
    from experiments.t64_quality.t64cs_hybrid import _fq_stacked
    stats = getattr(model, "_qat_scale_stats", None) if scale_mode == "q15" else None
    if scale_mode == "q15" and stats is None:
        raise ValueError("call set_qat_scale('q15') before enabling fused QAT")
    fq2d = partial(fused_fake_quantize_tile_int4, scale_mode=scale_mode, stats=stats)
    for module in model.modules():
        module._qat_quantize = fq2d
        if hasattr(module, "w_gate_up"):  # stacked MoE expert pools
            module._opt_fq_stacked = lambda w, _q=fq2d: _fq_stacked(w, _q)
            module._opt_fq_stacked_scale = scale_mode

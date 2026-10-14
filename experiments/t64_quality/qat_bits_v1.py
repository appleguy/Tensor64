"""Optional lower-bit tile fake-quant (INT3) without touching pinned model modules.

Default (4 bits) never patches anything, so existing behavior is byte-identical.
Same 8x64 tiles, symmetric per-tile scale = max|w| / qmax, STE backprop.
"""
from __future__ import annotations

import torch


def fake_quantize_tile_bits(w: torch.Tensor, bits: int, tile_rows: int = 8, tile_cols: int = 64) -> torch.Tensor:
    qmax = float(2 ** (bits - 1) - 1)      # 3 bits -> 3, codes in [-4, 3]
    qmin = -qmax - 1.0
    rows, cols = w.shape
    assert rows % tile_rows == 0 and cols % tile_cols == 0
    t = w.view(rows // tile_rows, tile_rows, cols // tile_cols, tile_cols).permute(0, 2, 1, 3)
    scales = torch.clamp(t.abs().amax(dim=(-2, -1), keepdim=True) / qmax, min=1e-8)
    quant = torch.clamp(torch.round(t / scales), qmin, qmax) * scales
    ste = t + (quant - t).detach()
    return ste.permute(0, 2, 1, 3).contiguous().view(rows, cols)


def apply_qat_bits(bits: int) -> None:
    """Rebind fake_quantize_tile_int4 in model modules (call before constructing the model)."""
    if bits == 4:
        return
    if bits not in (2, 3, 5, 6, 8):
        raise ValueError("unsupported qat_bits")
    from experiments.t64_quality import model as base, t64cs_hybrid as hybrid

    def fq(w, tile_rows=8, tile_cols=64, _b=bits):
        return fake_quantize_tile_bits(w, _b, tile_rows, tile_cols)
    base.fake_quantize_tile_int4 = fq
    hybrid.fake_quantize_tile_int4 = fq

"""Compose F2 trainable row scales with exact target tile metadata/fake quant."""

from __future__ import annotations

import mlx.core as mx

from f2_fake_quant import fake_quantize_weight_tile
from f2_scale_metadata import encode_row_scale_tile


def fake_quantize_tile_from_scales(
    weights: mx.array,
    row_scales: tuple[float, ...],
    bits: int,
) -> tuple[mx.array, tuple[int, ...], int]:
    """Quantize one eight-row tile from explicit positive desired row scales.

    The returned mantissas/exponent are the exact metadata representation used
    for the forward fake-quantized weights.
    """
    mantissas, exponent = encode_row_scale_tile(row_scales)
    quantized = fake_quantize_weight_tile(weights, mantissas, exponent, bits)
    return quantized, mantissas, exponent

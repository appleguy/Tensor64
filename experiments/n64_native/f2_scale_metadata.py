"""Encode/decode F2 eight-row shared-exponent weight-scale metadata."""

from __future__ import annotations

import math

from f2_quantization import row_scale_from_q15


def encode_row_scale_tile(scales: tuple[float, ...]) -> tuple[tuple[int, ...], int]:
    """Encode eight positive row scales as Q15 mantissas plus one shared exponent.

    The shared exponent is chosen so the largest requested row scale maps into
    the normalized mantissa interval [16384, 32767]. Smaller row mantissas may
    legitimately fall below 16384; values that would round to zero are retained
    as the minimum legal mantissa 1 so underflow remains explicit/measurable.
    """
    if len(scales) != 8:
        raise ValueError("row-scale tile requires exactly eight scales")
    if any(not math.isfinite(value) or value <= 0.0 for value in scales):
        raise ValueError("row scales must be finite and positive")

    largest = max(scales)
    exponent = math.floor(math.log2(largest)) + 1
    unit = math.ldexp(1.0, exponent) / 32768.0

    mantissas = []
    for scale in scales:
        mantissa = int(math.floor(scale / unit + 0.5))
        mantissas.append(min(32767, max(1, mantissa)))

    largest_mantissa = max(mantissas)
    if not 16384 <= largest_mantissa <= 32767:
        raise AssertionError("shared-exponent normalization invariant failed")
    return tuple(mantissas), exponent


def decode_row_scale_tile(
    mantissas: tuple[int, ...], exponent: int
) -> tuple[float, ...]:
    if len(mantissas) != 8:
        raise ValueError("row-scale tile requires exactly eight mantissas")
    return tuple(row_scale_from_q15(value, exponent) for value in mantissas)

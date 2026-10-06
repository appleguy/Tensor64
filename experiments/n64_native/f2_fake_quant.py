"""Differentiable fixed-scale fake quantization for the N64-native F2 pilot.

Forward values match the scalar integer quantization oracle. Scale/exponent
selection remains explicit and external. Gradients use a straight-through
estimator so this module can be inserted into training without changing the
target forward codebook.
"""

from __future__ import annotations

import math

import mlx.core as mx

from f2_quantization import ACTIVATION_CODE_MAX, WEIGHT_CODE_RANGES


def _ste(original: mx.array, quantized: mx.array) -> mx.array:
    return original + mx.stop_gradient(quantized - original)


def fake_quantize_activation(x: mx.array, exponent: int) -> mx.array:
    """Apply the ±8191 activation codebook at explicit power-of-two scale."""
    if not isinstance(exponent, int) or isinstance(exponent, bool):
        raise ValueError("activation exponent must be an integer")
    scale = math.ldexp(1.0, exponent)
    codes = mx.floor(x / scale + 0.5)
    codes = mx.clip(codes, -ACTIVATION_CODE_MAX, ACTIVATION_CODE_MAX)
    quantized = codes * scale
    return _ste(x, quantized)


def fake_quantize_weight(x: mx.array, scale: float, bits: int) -> mx.array:
    """Apply one explicit positive row scale and the INT2/INT4 signed codebook."""
    if bits not in WEIGHT_CODE_RANGES:
        raise ValueError("weight precision must be INT2 or INT4")
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("weight scale must be finite and positive")
    q_min, q_max, _ = WEIGHT_CODE_RANGES[bits]
    codes = mx.floor(x / scale + 0.5)
    codes = mx.clip(codes, q_min, q_max)
    quantized = codes * scale
    return _ste(x, quantized)

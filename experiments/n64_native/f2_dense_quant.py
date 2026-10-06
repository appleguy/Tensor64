"""Observed-scale dense fake quantization for N64-native F2.

The observer introduces no learned model parameters. It selects the smallest
per-row scale that fits the current weights in the target asymmetric signed
codebook, then rounds those scales through the exact eight-row shared-exponent
Q15 metadata before applying the weight codebook with an STE.
"""

from __future__ import annotations

import math

import mlx.core as mx

from f2_fake_quant import _ste
from f2_quantization import WEIGHT_CODE_RANGES




def fake_quantize_activation_observed(x: mx.array) -> mx.array:
    """Select one power-of-two activation scale per final-dimension vector."""
    if x.ndim < 1 or x.shape[-1] == 0:
        raise ValueError("activation observer requires a non-empty final dimension")
    max_abs = mx.max(mx.abs(x), axis=-1, keepdims=True)
    desired_scale = mx.maximum(
        max_abs / 8191.0,
        mx.array(2.0 ** -30, dtype=x.dtype),
    )
    exponent = mx.ceil(mx.log2(desired_scale))
    scale = mx.stop_gradient(mx.exp(exponent * math.log(2.0)))
    codes = mx.floor(x / scale + 0.5)
    codes = mx.clip(codes, -8191, 8191)
    quantized = codes * scale
    return _ste(x, quantized)



def fake_quantized_linear_observed(
    x: mx.array,
    weight: mx.array,
    bits: int,
    *,
    requantize_output: bool = True,
) -> mx.array:
    """Biasless target dense projection with observed activation/weight scales."""
    if weight.ndim != 2:
        raise ValueError("weight must be a matrix")
    if x.ndim < 1 or x.shape[-1] != weight.shape[1]:
        raise ValueError("input width must match weight columns")
    if not isinstance(requantize_output, bool):
        raise ValueError("requantize_output must be boolean")

    quantized_x = fake_quantize_activation_observed(x)
    quantized_weight = fake_quantize_weight_matrix_observed(weight, bits)
    y = mx.matmul(quantized_x, quantized_weight.T)
    if requantize_output:
        y = fake_quantize_activation_observed(y)
    return y

def fake_quantize_weight_matrix_observed(
    weights: mx.array,
    bits: int,
) -> mx.array:
    if bits not in WEIGHT_CODE_RANGES:
        raise ValueError("weight precision must be INT2 or INT4")
    if weights.ndim != 2 or weights.shape[0] == 0 or weights.shape[0] % 8:
        raise ValueError("target weight matrix rows must be a non-empty multiple of eight")

    q_min, q_max, _ = WEIGHT_CODE_RANGES[bits]
    positive = mx.maximum(weights, 0.0)
    negative = mx.maximum(-weights, 0.0)
    positive_scale = mx.max(positive, axis=1) / float(q_max)
    negative_scale = mx.max(negative, axis=1) / float(-q_min)
    desired = mx.maximum(positive_scale, negative_scale)
    desired = mx.maximum(desired, mx.array(2.0 ** -30, dtype=weights.dtype))
    desired = mx.stop_gradient(desired)

    quantized_tiles = []
    for start in range(0, weights.shape[0], 8):
        tile = weights[start : start + 8]
        scales = desired[start : start + 8]
        largest = mx.max(scales)
        exponent = mx.floor(mx.log2(largest)) + 1.0
        unit = mx.exp(exponent * math.log(2.0)) / 32768.0
        mantissas = mx.clip(mx.floor(scales / unit + 0.5), 1.0, 32767.0)
        decoded_scales = mx.stop_gradient(mantissas * unit)[:, None]

        codes = mx.floor(tile / decoded_scales + 0.5)
        codes = mx.clip(codes, q_min, q_max)
        quantized = codes * decoded_scales
        quantized_tiles.append(_ste(tile, quantized))

    return mx.concatenate(quantized_tiles, axis=0)

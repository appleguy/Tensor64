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
from f2_numerics import (
    SIGMOID_Q8_8_MAX,
    SIGMOID_Q8_8_MIN,
    sigmoid_q15_table,
)
from f2_quantization import WEIGHT_CODE_RANGES






def _observed_activation_codes(x: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    if x.ndim < 1 or x.shape[-1] == 0:
        raise ValueError("activation observer requires a non-empty final dimension")
    max_abs = mx.max(mx.abs(x), axis=-1, keepdims=True)
    desired_scale = mx.maximum(
        max_abs / 8191.0,
        mx.array(2.0 ** -30, dtype=x.dtype),
    )
    exponent = mx.ceil(mx.log2(desired_scale))
    scale = mx.stop_gradient(mx.exp(exponent * math.log(2.0)))
    codes = mx.clip(mx.floor(x / scale + 0.5), -8191, 8191)
    return codes, mx.stop_gradient(exponent), scale


def fake_quantize_residual_add_observed(
    left: mx.array,
    right: mx.array,
) -> mx.array:
    """Align observed activation codes in a wide domain, add, and clamp once."""
    if left.shape != right.shape:
        raise ValueError("residual operands must have equal shapes")
    left_codes, _, left_scale = _observed_activation_codes(left)
    right_codes, _, right_scale = _observed_activation_codes(right)

    smooth = left + right
    _, _, output_scale = _observed_activation_codes(smooth)

    # All scales are exact powers of two. Re-express each integer code at the
    # selected output exponent using the project-wide ties-positive rule.
    aligned_left = mx.floor(left_codes * left_scale / output_scale + 0.5)
    aligned_right = mx.floor(right_codes * right_scale / output_scale + 0.5)
    output_codes = mx.clip(aligned_left + aligned_right, -8191, 8191)
    quantized = output_codes * output_scale
    return _ste(smooth, quantized)

def fake_quantize_activation_observed(x: mx.array) -> mx.array:
    """Select one power-of-two activation scale per final-dimension vector."""
    codes, _, scale = _observed_activation_codes(x)
    quantized = codes * scale
    return _ste(x, quantized)


def fake_quantize_silu_observed(x: mx.array) -> mx.array:
    """Apply the target integer SiLU contract at the observed activation scale."""
    codes, _, scale = _observed_activation_codes(x)
    logit_codes = mx.floor(codes * scale * 256.0 + 0.5)
    logit_codes = mx.clip(logit_codes, SIGMOID_Q8_8_MIN, SIGMOID_Q8_8_MAX)
    table = mx.array(sigmoid_q15_table(), dtype=mx.int32)
    gate_codes = table[logit_codes.astype(mx.int32) - SIGMOID_Q8_8_MIN].astype(
        mx.int64
    )
    numerator = codes.astype(mx.int64) * gate_codes
    output_codes = mx.floor_divide(2 * numerator + 32768, 65536)
    output_codes = mx.clip(output_codes, -8191, 8191)
    quantized = output_codes.astype(x.dtype) * scale
    smooth = x * mx.sigmoid(x)
    return _ste(smooth, quantized)







def fake_quantize_int16_channels_observed(values: mx.array) -> mx.array:
    """Quantize resident per-channel coefficients with power-of-two scales.

    The first dimension is the channel dimension. Remaining dimensions belong
    to that channel and share one observed exponent. The target symmetric
    coefficient bound is ±32767.
    """
    if values.ndim < 1 or values.shape[0] == 0:
        raise ValueError("INT16 channel observer requires a non-empty first dimension")
    if values.ndim == 1:
        reduce_axes = None
        max_abs = mx.abs(values)
    else:
        reduce_axes = tuple(range(1, values.ndim))
        max_abs = mx.max(mx.abs(values), axis=reduce_axes)
    desired_scale = mx.maximum(
        max_abs / 32767.0,
        mx.array(2.0 ** -30, dtype=values.dtype),
    )
    exponent = mx.ceil(mx.log2(desired_scale))
    scale = mx.stop_gradient(mx.exp(exponent * math.log(2.0)))
    reshape = (values.shape[0],) + (1,) * (values.ndim - 1)
    scale = scale.reshape(reshape)
    codes = mx.clip(mx.floor(values / scale + 0.5), -32767, 32767)
    quantized = codes * scale
    return _ste(values, quantized)

def fake_quantize_rmsnorm_observed(
    x: mx.array,
    gamma: mx.array,
    epsilon: float = 1.0e-5,
) -> mx.array:
    """Target RMSNorm with observed Q13 gamma and output activation exponent."""
    if x.ndim < 1 or gamma.ndim != 1 or x.shape[-1] != gamma.shape[0]:
        raise ValueError("gamma must match the RMSNorm final dimension")
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and positive")

    # Preserve deterministic left-to-right FP32 CPU reduction order.
    sum_squares = mx.zeros(x.shape[:-1], dtype=mx.float32)
    for index in range(x.shape[-1]):
        sample = x[..., index].astype(mx.float32)
        sum_squares = sum_squares + sample * sample
    mean_square = sum_squares / float(x.shape[-1])
    inv_rms = 1.0 / mx.sqrt(mean_square + epsilon)

    gamma_codes = mx.clip(mx.floor(gamma * 8192.0 + 0.5), -(1 << 15), (1 << 15) - 1)
    quantized_gamma = _ste(gamma, gamma_codes / 8192.0)
    smooth = x.astype(mx.float32) * inv_rms[..., None] * quantized_gamma

    max_abs = mx.max(mx.abs(smooth), axis=-1, keepdims=True)
    desired_scale = mx.maximum(
        max_abs / 8191.0,
        mx.array(2.0 ** -30, dtype=smooth.dtype),
    )
    exponent = mx.ceil(mx.log2(desired_scale))
    scale = mx.stop_gradient(mx.exp(exponent * math.log(2.0)))
    codes = mx.clip(mx.floor(smooth / scale + 0.5), -8191, 8191)
    quantized = codes * scale
    return _ste(smooth, quantized)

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

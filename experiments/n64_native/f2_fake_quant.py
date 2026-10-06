"""Differentiable fixed-scale fake quantization for the N64-native F2 pilot.

Forward values match the scalar integer quantization oracle. Scale/exponent
selection remains explicit and external. Gradients use a straight-through
estimator so this module can be inserted into training without changing the
target forward codebook.
"""

from __future__ import annotations

import math

import mlx.core as mx

from f2_numerics import (
    PROPOSAL_TANH_Q8_8_MAX,
    PROPOSAL_TANH_Q8_8_MIN,
    SIGMOID_Q8_8_MAX,
    SIGMOID_Q8_8_MIN,
    SOFTMAX_EXP_Q8_8_MAX,
    SOFTMAX_EXP_Q8_8_MIN,
    proposal_tanh_q14_table,
    sigmoid_q15_table,
    softmax_exp_q15_table,
)
from f2_quantization import (
    ACTIVATION_CODE_MAX,
    WEIGHT_CODE_RANGES,
    row_scale_from_q15,
)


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


def fake_quantize_weight_tile(
    weights: mx.array,
    mantissas: tuple[int, ...],
    exponent: int,
    bits: int,
) -> mx.array:
    """Fake-quantize one target eight-output-row weight tile.

    Metadata is exactly the candidate pack contract: eight positive Q15 row
    mantissas sharing one signed power-of-two exponent.
    """
    if weights.ndim != 2 or weights.shape[0] != 8:
        raise ValueError("target weight tile must have exactly eight output rows")
    if len(mantissas) != 8:
        raise ValueError("target weight tile requires eight row-scale mantissas")
    if any(
        not isinstance(value, int)
        or isinstance(value, bool)
        or not 1 <= value <= 32767
        for value in mantissas
    ):
        raise ValueError("row-scale mantissas must be in [1, 32767]")
    if not isinstance(exponent, int) or isinstance(exponent, bool):
        raise ValueError("shared row-scale exponent must be an integer")
    if bits not in WEIGHT_CODE_RANGES:
        raise ValueError("weight precision must be INT2 or INT4")

    q_min, q_max, _ = WEIGHT_CODE_RANGES[bits]
    scales = mx.array(
        [math.ldexp(value / 32768.0, exponent) for value in mantissas],
        dtype=weights.dtype,
    )[:, None]
    codes = mx.floor(weights / scales + 0.5)
    codes = mx.clip(codes, q_min, q_max)
    quantized = codes * scales
    return _ste(weights, quantized)


def fake_quantize_sigmoid_q15(logits: mx.array) -> mx.array:
    """Use the exact Q8.8→Q15 sigmoid LUT in forward with sigmoid gradients."""
    logit_codes = mx.floor(logits * 256.0 + 0.5)
    logit_codes = mx.clip(logit_codes, SIGMOID_Q8_8_MIN, SIGMOID_Q8_8_MAX)
    table = mx.array(sigmoid_q15_table(), dtype=mx.int32)
    indices = logit_codes.astype(mx.int32) - SIGMOID_Q8_8_MIN
    q15_codes = table[indices]
    quantized = q15_codes.astype(logits.dtype) / 32767.0
    return _ste(mx.sigmoid(logits), quantized)




def fake_quantize_proposal_tanh_q14(logits: mx.array) -> mx.array:
    """Use exact Q8.8→Q14 proposal tanh LUT forward with tanh gradients."""
    logit_codes = mx.floor(logits * 256.0 + 0.5)
    logit_codes = mx.clip(
        logit_codes, PROPOSAL_TANH_Q8_8_MIN, PROPOSAL_TANH_Q8_8_MAX
    )
    table = mx.array(proposal_tanh_q14_table(), dtype=mx.int32)
    indices = logit_codes.astype(mx.int32) - PROPOSAL_TANH_Q8_8_MIN
    q14_codes = table[indices]
    quantized = q14_codes.astype(logits.dtype) / 16384.0
    return _ste(mx.tanh(logits), quantized)

def fake_quantize_recurrent_update(
    state: mx.array, proposal: mx.array, update_logit: mx.array
) -> mx.array:
    """Exact F2 recurrent integer forward with smooth float gradients."""
    if state.shape != proposal.shape or state.shape != update_logit.shape:
        raise ValueError("state, proposal, and update_logit must have equal shapes")

    state_codes = mx.clip(mx.floor(state * 16384.0 + 0.5), -16383, 16383).astype(
        mx.int64
    )
    proposal_codes = mx.clip(
        mx.floor(proposal * 16384.0 + 0.5), -16383, 16383
    ).astype(mx.int64)
    logit_codes = mx.clip(
        mx.floor(update_logit * 256.0 + 0.5),
        SIGMOID_Q8_8_MIN,
        SIGMOID_Q8_8_MAX,
    ).astype(mx.int32)
    table = mx.array(sigmoid_q15_table(), dtype=mx.int32)
    gate = table[logit_codes - SIGMOID_Q8_8_MIN].astype(mx.int64)
    retain = 32767 - gate
    numerator = retain * state_codes + gate * proposal_codes
    rounded = mx.floor_divide(2 * numerator + 32768, 65536)
    rounded = mx.clip(rounded, -(1 << 15), (1 << 15) - 1)
    quantized = rounded.astype(state.dtype) / 16384.0

    smooth_gate = mx.sigmoid(update_logit)
    smooth = (1.0 - smooth_gate) * state + smooth_gate * proposal
    return _ste(smooth, quantized)


def fake_quantize_kv_int8(x: mx.array, mantissa: int, exponent: int) -> mx.array:
    """Apply supplied F2 KV Q15 scale metadata with exact signed INT8 forward."""
    scale = row_scale_from_q15(mantissa, exponent)
    codes = mx.floor(x / scale + 0.5)
    codes = mx.clip(codes, -127, 127)
    quantized = codes * scale
    return _ste(x, quantized)




def _observed_kv_int8_codes(
    x: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Return codes, per-position mantissas, per-head exponents, and scales."""
    if x.ndim != 4:
        raise ValueError("F2 observed KV quantization requires [B,H,T,D]")
    max_abs = mx.max(mx.abs(x), axis=-1)
    desired_scale = mx.maximum(max_abs / 127.0, 2.0 ** -30)
    head_max = mx.max(desired_scale, axis=(0, 2))
    head_exponent = mx.stop_gradient(mx.floor(mx.log2(head_max)) + 1.0)
    head_unit = mx.stop_gradient(
        mx.exp(head_exponent * math.log(2.0)) / 32768.0
    )
    mantissa = mx.stop_gradient(
        mx.clip(
            mx.floor(desired_scale / head_unit[None, :, None] + 0.5),
            1.0,
            32767.0,
        )
    )
    scale = mx.stop_gradient(mantissa * head_unit[None, :, None])
    codes = mx.clip(mx.floor(x / scale[..., None] + 0.5), -127.0, 127.0)
    return codes, mantissa, head_exponent, scale


def fake_quantize_kv_int8_observed(x: mx.array) -> mx.array:
    """Observe legal F2 KV INT8 scale metadata for [B,H,T,D] tensors."""
    codes, _, _, scale = _observed_kv_int8_codes(x)
    quantized = codes * scale[..., None]
    return _ste(x, quantized)


def fake_quantize_attention_scores_q8_8_observed(
    query: mx.array,
    key: mx.array,
) -> mx.array:
    """Observe target Q/K metadata and form exact 64-wide Q8.8 scores.

    Query vectors use the target ±8191 power-of-two activation codebook.
    Keys use one fixed exponent per KV head plus one positive Q15 mantissa per
    position/head. GQA replication happens on integer key codes and metadata.
    """
    if query.ndim != 4 or key.ndim != 4:
        raise ValueError("F2 observed attention scores require [B,H,T,D] tensors")
    if query.shape[0] != key.shape[0]:
        raise ValueError("query/key batch dimensions must match")
    if query.shape[-1] != 64 or key.shape[-1] != 64:
        raise ValueError("F2 attention score requires head_dim=64")
    if query.shape[1] % key.shape[1]:
        raise ValueError("query heads must divide evenly by KV heads")

    query_max_abs = mx.max(mx.abs(query), axis=-1)
    query_desired_scale = mx.maximum(query_max_abs / ACTIVATION_CODE_MAX, 2.0 ** -30)
    query_exponent = mx.stop_gradient(mx.ceil(mx.log2(query_desired_scale)))
    query_scale = mx.stop_gradient(
        mx.exp(query_exponent * math.log(2.0))
    )
    query_codes = mx.clip(
        mx.floor(query / query_scale[..., None] + 0.5),
        -ACTIVATION_CODE_MAX,
        ACTIVATION_CODE_MAX,
    ).astype(mx.int32)

    key_codes, key_mantissa, key_exponent, _ = _observed_kv_int8_codes(key)
    key_codes = key_codes.astype(mx.int32)
    key_mantissa = key_mantissa.astype(mx.int64)
    key_exponent = key_exponent.astype(mx.int64)

    repeats = query.shape[1] // key.shape[1]
    if repeats != 1:
        key_codes = mx.repeat(key_codes, repeats, axis=1)
        key_mantissa = mx.repeat(key_mantissa, repeats, axis=1)
        key_exponent = mx.repeat(key_exponent, repeats, axis=0)

    batch, heads, query_length, _ = query.shape
    key_length = key.shape[2]
    dot = mx.zeros((batch, heads, query_length, key_length), dtype=mx.int32)
    for coordinate in range(64):
        q_coordinate = query_codes[..., coordinate][..., :, None]
        k_coordinate = key_codes[..., coordinate][..., None, :]
        dot = dot + q_coordinate * k_coordinate

    numerator = dot.astype(mx.int64) * key_mantissa[:, :, None, :]
    exponent_sum = query_exponent.astype(mx.int64) + key_exponent[None, :, None]
    positive_shift = mx.maximum(exponent_sum, 0)[..., None]
    negative_shift = mx.maximum(-exponent_sum, 0)[..., None]
    numerator = numerator << positive_shift
    denominator = mx.full(numerator.shape, 1024, dtype=mx.int64) << negative_shift
    code = mx.floor_divide(2 * numerator + denominator, 2 * denominator)
    quantized = code.astype(query.dtype) / 256.0

    repeated_key = key if repeats == 1 else mx.repeat(key, repeats, axis=1)
    smooth = mx.matmul(query, repeated_key.swapaxes(-1, -2)) / 8.0
    return _ste(smooth, quantized)


def fake_quantize_attention_score_q8_8(
    query: mx.array,
    key: mx.array,
    query_exponent: int,
    key_mantissa: int,
    key_exponent: int,
) -> mx.array:
    """Exact 64-wide quantized attention score forward with dot gradients."""
    if query.shape != key.shape or query.ndim < 1 or query.shape[-1] != 64:
        raise ValueError("F2 attention score requires equal shapes ending in 64")
    if not isinstance(query_exponent, int) or isinstance(query_exponent, bool):
        raise ValueError("query_exponent must be an integer")
    if not isinstance(key_exponent, int) or isinstance(key_exponent, bool):
        raise ValueError("key_exponent must be an integer")
    if (
        not isinstance(key_mantissa, int)
        or isinstance(key_mantissa, bool)
        or not 1 <= key_mantissa <= 32767
    ):
        raise ValueError("key_mantissa must be in [1, 32767]")

    query_scale = math.ldexp(1.0, query_exponent)
    key_scale = row_scale_from_q15(key_mantissa, key_exponent)
    query_codes = mx.clip(
        mx.floor(query / query_scale + 0.5), -ACTIVATION_CODE_MAX, ACTIVATION_CODE_MAX
    ).astype(mx.int64)
    key_codes = mx.clip(mx.floor(key / key_scale + 0.5), -127, 127).astype(mx.int64)
    dot = mx.sum(query_codes * key_codes, axis=-1)
    numerator = dot * key_mantissa
    exponent_sum = query_exponent + key_exponent
    denominator = 1024
    if exponent_sum >= 0:
        numerator = numerator * (1 << exponent_sum)
    else:
        denominator <<= -exponent_sum
    code = mx.floor_divide(2 * numerator + denominator, 2 * denominator)
    quantized = code.astype(query.dtype) / 256.0
    smooth = mx.sum(query * key, axis=-1) / 8.0
    return _ste(smooth, quantized)

def fake_quantize_softmax_exp_q15(score_delta: mx.array) -> mx.array:
    """Use exact Q8.8→Q15 softmax-exp LUT in forward with exp gradients."""
    codes = mx.floor(score_delta * 256.0 + 0.5)
    codes = mx.clip(codes, SOFTMAX_EXP_Q8_8_MIN, SOFTMAX_EXP_Q8_8_MAX)
    table = mx.array(softmax_exp_q15_table(), dtype=mx.int32)
    indices = codes.astype(mx.int32) - SOFTMAX_EXP_Q8_8_MIN
    q15_codes = table[indices]
    quantized = q15_codes.astype(score_delta.dtype) / 32767.0
    smooth = mx.exp(mx.clip(score_delta, -16.0, 0.0))
    return _ste(smooth, quantized)



def fake_quantize_causal_attention_probabilities_q15(
    scores: mx.array,
) -> mx.array:
    """Normalize causal attention scores into exact Q15 probability mass.

    Forward values follow the candidate contract: subtract the valid-row
    maximum, evaluate the Q8.8 -> Q15 exp LUT, floor each normalized mass,
    then assign the residual to the first maximum-score position. Gradients
    follow ordinary masked softmax.
    """
    if scores.ndim != 4:
        raise ValueError("F2 attention probabilities require [B,H,Q,K] scores")
    query_length = scores.shape[-2]
    key_length = scores.shape[-1]
    if query_length != key_length:
        raise ValueError("F2 v1 causal attention requires equal Q/K lengths")

    q_index = mx.arange(query_length)[:, None]
    k_index = mx.arange(key_length)[None, :]
    valid = k_index <= q_index
    valid_4d = valid[None, None, :, :]

    masked_scores = mx.where(valid_4d, scores, -1.0e9)
    row_max = mx.max(masked_scores, axis=-1, keepdims=True)
    delta_codes = mx.floor((scores - row_max) * 256.0 + 0.5)
    delta_codes = mx.clip(
        delta_codes, SOFTMAX_EXP_Q8_8_MIN, SOFTMAX_EXP_Q8_8_MAX
    ).astype(mx.int32)

    table = mx.array(softmax_exp_q15_table(), dtype=mx.int64)
    exp_codes = table[delta_codes - SOFTMAX_EXP_Q8_8_MIN]
    exp_codes = mx.where(valid_4d, exp_codes, 0)

    total = mx.sum(exp_codes, axis=-1, keepdims=True)
    probability_codes = mx.floor_divide(32767 * exp_codes, total)
    residual = 32767 - mx.sum(probability_codes, axis=-1, keepdims=True)
    first_max = mx.argmax(exp_codes, axis=-1)
    positions = mx.arange(key_length)
    winner = positions[None, None, None, :] == first_max[..., None]
    probability_codes = probability_codes + residual * winner

    quantized = probability_codes.astype(scores.dtype) / 32767.0
    smooth = mx.softmax(masked_scores, axis=-1)
    return _ste(smooth, quantized)


def fake_quantize_attention_value_mix_observed(
    probabilities: mx.array,
    value: mx.array,
) -> mx.array:
    """Mix INT8 V through exact staged signed16/Q15 target arithmetic.

    V uses one observed fixed exponent per KV head and one positive Q15
    mantissa per position. Each code is staged as round(v*m/256), probability
    mass is accumulated in signed32, and the result is shifted by 15 before
    restoring the common head scale.
    """
    if probabilities.ndim != 4 or value.ndim != 4:
        raise ValueError("F2 attention value mix requires [B,H,Q,K] and [B,H,K,D]")
    if probabilities.shape[0] != value.shape[0]:
        raise ValueError("probability/value batch dimensions must match")
    if probabilities.shape[-1] != value.shape[2]:
        raise ValueError("probability key length must match V length")
    if probabilities.shape[1] % value.shape[1]:
        raise ValueError("query heads must divide evenly by KV heads")

    value_codes, mantissa, head_exponent, _ = _observed_kv_int8_codes(value)
    repeats = probabilities.shape[1] // value.shape[1]
    if repeats != 1:
        value_codes = mx.repeat(value_codes, repeats, axis=1)
        mantissa = mx.repeat(mantissa, repeats, axis=1)
        head_exponent = mx.repeat(head_exponent, repeats, axis=0)
        smooth_value = mx.repeat(value, repeats, axis=1)
    else:
        smooth_value = value

    staged_numerator = value_codes.astype(mx.int64) * mantissa.astype(mx.int64)[..., None]
    staged = mx.floor_divide(2 * staged_numerator + 256, 512)
    staged = mx.clip(staged, -(1 << 15), (1 << 15) - 1)

    probability_codes = mx.floor(probabilities * 32767.0 + 0.5).astype(mx.int64)
    total = mx.sum(
        probability_codes[..., None] * staged[:, :, None, :, :],
        axis=-2,
    )
    mixed_codes = mx.floor_divide(2 * total + 32768, 65536)
    mixed_codes = mx.clip(mixed_codes, -(1 << 15), (1 << 15) - 1)

    head_scale = mx.exp(
        (head_exponent.astype(probabilities.dtype) - 7.0) * math.log(2.0)
    )
    quantized = mixed_codes.astype(probabilities.dtype) * head_scale[None, :, None, None]
    smooth = mx.matmul(probabilities, smooth_value)
    return _ste(smooth, quantized)


def _align_activation_codes(
    codes: mx.array, source_exponent: int, target_exponent: int
) -> mx.array:
    shift = source_exponent - target_exponent
    if shift >= 0:
        return codes * (1 << shift)
    denominator = 1 << (-shift)
    return mx.floor_divide(2 * codes + denominator, 2 * denominator)




def fake_quantize_rmsnorm_q13(
    x: mx.array,
    gamma_q13: tuple[int, ...],
    output_exponent: int,
    epsilon: float = 1.0e-5,
) -> mx.array:
    """CPU-FP32 RMSNorm/Q13-gamma forward with activation requantization."""
    if x.ndim < 1 or x.shape[-1] != len(gamma_q13) or not gamma_q13:
        raise ValueError("gamma_q13 must match the non-empty final dimension")
    if any(
        not isinstance(code, int)
        or isinstance(code, bool)
        or code < -(1 << 15)
        or code > (1 << 15) - 1
        for code in gamma_q13
    ):
        raise ValueError("gamma_q13 values must fit signed int16")
    if not isinstance(output_exponent, int) or isinstance(output_exponent, bool):
        raise ValueError("output_exponent must be an integer")
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and positive")

    # Preserve the CPU reference's deterministic left-to-right FP32 reduction.
    sum_squares = mx.zeros(x.shape[:-1], dtype=mx.float32)
    for index in range(x.shape[-1]):
        sample = x[..., index].astype(mx.float32)
        sum_squares = sum_squares + sample * sample
    mean_square = sum_squares / float(x.shape[-1])
    inv_rms = 1.0 / mx.sqrt(mean_square + epsilon)
    gamma = mx.array(gamma_q13, dtype=mx.float32) / 8192.0
    smooth = x.astype(mx.float32) * inv_rms[..., None] * gamma

    scale = math.ldexp(1.0, output_exponent)
    codes = mx.floor(smooth / scale + 0.5)
    codes = mx.clip(codes, -ACTIVATION_CODE_MAX, ACTIVATION_CODE_MAX)
    quantized = codes * scale
    return _ste(smooth, quantized)

def fake_quantize_residual_add(
    left: mx.array,
    right: mx.array,
    left_exponent: int,
    right_exponent: int,
    output_exponent: int,
) -> mx.array:
    """Exact activation quantize/alignment/add/clamp forward with add gradients."""
    if left.shape != right.shape:
        raise ValueError("residual operands must have equal shapes")
    for name, exponent in (
        ("left_exponent", left_exponent),
        ("right_exponent", right_exponent),
        ("output_exponent", output_exponent),
    ):
        if not isinstance(exponent, int) or isinstance(exponent, bool):
            raise ValueError(f"{name} must be an integer")

    left_scale = math.ldexp(1.0, left_exponent)
    right_scale = math.ldexp(1.0, right_exponent)
    left_codes = mx.clip(
        mx.floor(left / left_scale + 0.5), -ACTIVATION_CODE_MAX, ACTIVATION_CODE_MAX
    ).astype(mx.int64)
    right_codes = mx.clip(
        mx.floor(right / right_scale + 0.5), -ACTIVATION_CODE_MAX, ACTIVATION_CODE_MAX
    ).astype(mx.int64)
    aligned_left = _align_activation_codes(left_codes, left_exponent, output_exponent)
    aligned_right = _align_activation_codes(right_codes, right_exponent, output_exponent)
    output_codes = mx.clip(
        aligned_left + aligned_right, -ACTIVATION_CODE_MAX, ACTIVATION_CODE_MAX
    )
    quantized = output_codes.astype(left.dtype) * math.ldexp(1.0, output_exponent)
    return _ste(left + right, quantized)

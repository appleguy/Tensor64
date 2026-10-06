"""Exact integer reference numerics for the N64-native F2 candidate."""

from __future__ import annotations


INT16_MIN = -(1 << 15)
INT16_MAX = (1 << 15) - 1
Q15_ONE_MINUS_LSB = INT16_MAX


def round_div_ties_positive(numerator: int, denominator: int) -> int:
    """Round numerator / denominator to nearest, breaking exact ties upward."""
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    return (2 * numerator + denominator) // (2 * denominator)


def saturate_int16(value: int) -> int:
    return min(INT16_MAX, max(INT16_MIN, value))


def recurrent_update_q14_q15(state: int, candidate: int, gate: int) -> int:
    """Exact F2/F3 bounded recurrent update from the architecture contract.

    state/candidate are signed Q14 codes. gate is Q15 in [0, 32767].
    The complementary coefficient is r=32767-g, intentionally preserving
    the contract's slight 1/32768 damping rather than renormalizing to 32768.
    """
    if not INT16_MIN <= state <= INT16_MAX:
        raise ValueError("state must fit signed int16")
    if not INT16_MIN <= candidate <= INT16_MAX:
        raise ValueError("candidate must fit signed int16")
    if not 0 <= gate <= Q15_ONE_MINUS_LSB:
        raise ValueError("gate must be in [0, 32767]")
    retain = Q15_ONE_MINUS_LSB - gate
    numerator = retain * state + gate * candidate
    return saturate_int16(round_div_ties_positive(numerator, 1 << 15))


SIGMOID_Q8_8_MIN = -(8 << 8)
SIGMOID_Q8_8_MAX = 8 << 8


def sigmoid_q15_table() -> tuple[int, ...]:
    """Return the architecture-contract Q15 sigmoid LUT for Q8.8 logits."""
    import math

    values = []
    for code in range(SIGMOID_Q8_8_MIN, SIGMOID_Q8_8_MAX + 1):
        probability = 1.0 / (1.0 + math.exp(-(code / 256.0)))
        scaled = probability * Q15_ONE_MINUS_LSB
        values.append(int(math.floor(scaled + 0.5)))
    return tuple(values)


_SIGMOID_Q15 = sigmoid_q15_table()


def sigmoid_q15_from_q8_8(logit: int) -> int:
    """Clamp a signed Q8.8 logit to [-8, 8] and return Q15 sigmoid."""
    clipped = min(SIGMOID_Q8_8_MAX, max(SIGMOID_Q8_8_MIN, logit))
    return _SIGMOID_Q15[clipped - SIGMOID_Q8_8_MIN]


def normalize_q15_probability_mass(exp_values: tuple[int, ...]) -> tuple[int, ...]:
    """Normalize nonnegative integer exponent weights to exact Q15 mass.

    Each probability first receives floor(32767 * E_i / sum(E)). Any residual
    mass is assigned to the first maximum-weight position, matching the fixed
    tie-order contract.
    """
    if not exp_values:
        raise ValueError("exp_values must be non-empty")
    if any(value < 0 for value in exp_values):
        raise ValueError("exp_values must be non-negative")
    total = sum(exp_values)
    if total <= 0:
        raise ValueError("exp_values must contain positive mass")
    probabilities = [Q15_ONE_MINUS_LSB * value // total for value in exp_values]
    residual = Q15_ONE_MINUS_LSB - sum(probabilities)
    max_index = max(range(len(exp_values)), key=exp_values.__getitem__)
    probabilities[max_index] += residual
    return tuple(probabilities)


def quantize_q14_bounded(value: float) -> int:
    """Quantize a bounded recurrent value to the F2 signed Q14 code range."""
    import math

    code = int(math.floor(value * (1 << 14) + 0.5))
    return min(16383, max(-16383, code))


def dequantize_q14(code: int) -> float:
    if not -16383 <= code <= 16383:
        raise ValueError("Q14 recurrent code must be in [-16383, 16383]")
    return code / float(1 << 14)


def quantize_q8_8_logit(value: float) -> int:
    """Quantize and clamp a gate logit for the exact sigmoid lookup table."""
    import math

    code = int(math.floor(value * 256.0 + 0.5))
    return min(SIGMOID_Q8_8_MAX, max(SIGMOID_Q8_8_MIN, code))


def silu_activation_code(input_code: int, input_exponent: int) -> int:
    """Apply the target Q8.8/Q15 SiLU gate to one activation code.

    The input/output share the activation's power-of-two exponent. The
    sigmoid lookup consumes the real input rounded to Q8.8, then the signed
    activation code is multiplied by the Q15 gate and shifted by 15 using the
    project-wide ties-positive rule.
    """
    if not isinstance(input_code, int) or isinstance(input_code, bool):
        raise ValueError("input_code must be an integer")
    if not -8191 <= input_code <= 8191:
        raise ValueError("input_code must be in [-8191, 8191]")
    if not isinstance(input_exponent, int) or isinstance(input_exponent, bool):
        raise ValueError("input_exponent must be an integer")

    q8_shift = input_exponent + 8
    if q8_shift >= 0:
        logit_code = input_code * (1 << q8_shift)
    else:
        logit_code = round_div_ties_positive(input_code, 1 << (-q8_shift))
    gate_code = sigmoid_q15_from_q8_8(logit_code)
    output_code = round_div_ties_positive(input_code * gate_code, 1 << 15)
    return min(8191, max(-8191, output_code))


def recurrent_update_float_contract(
    state: float, candidate: float, update_logit: float
) -> float:
    """Apply one F2 recurrent step through the target integer contract."""
    state_code = quantize_q14_bounded(state)
    candidate_code = quantize_q14_bounded(candidate)
    gate_code = sigmoid_q15_from_q8_8(quantize_q8_8_logit(update_logit))
    updated = recurrent_update_q14_q15(state_code, candidate_code, gate_code)
    return dequantize_q14(updated)


def stage_int8_value_with_q15_mantissa(value_code: int, mantissa: int) -> int:
    """Stage one signed INT8 V code into the common-head signed16 domain."""
    if not -127 <= value_code <= 127:
        raise ValueError("value_code must be in [-127, 127]")
    if not 1 <= mantissa <= 32767:
        raise ValueError("mantissa must be in [1, 32767]")
    staged = round_div_ties_positive(value_code * mantissa, 256)
    return saturate_int16(staged)


def accumulate_attention_values_q15(
    probabilities: tuple[int, ...], staged_values: tuple[int, ...]
) -> int:
    """Accumulate exact Q15 probability mass against signed16 staged values."""
    if len(probabilities) != len(staged_values) or not probabilities:
        raise ValueError("probabilities and staged_values must be equal non-empty arrays")
    if any(value < 0 or value > 32767 for value in probabilities):
        raise ValueError("probabilities must be Q15 non-negative codes")
    if sum(probabilities) != 32767:
        raise ValueError("probabilities must sum exactly to 32767")
    if any(value < INT16_MIN or value > INT16_MAX for value in staged_values):
        raise ValueError("staged values must fit signed int16")
    total = sum(p * value for p, value in zip(probabilities, staged_values))
    return saturate_int16(round_div_ties_positive(total, 1 << 15))


SOFTMAX_EXP_Q8_8_MIN = -(16 << 8)
SOFTMAX_EXP_Q8_8_MAX = 0


def softmax_exp_q15_table() -> tuple[int, ...]:
    """Return Q15 exp LUT for Q8.8 softmax deltas clipped to [-16, 0]."""
    import math

    values = []
    for code in range(SOFTMAX_EXP_Q8_8_MIN, SOFTMAX_EXP_Q8_8_MAX + 1):
        scaled = math.exp(code / 256.0) * Q15_ONE_MINUS_LSB
        values.append(int(math.floor(scaled + 0.5)))
    return tuple(values)


_SOFTMAX_EXP_Q15 = softmax_exp_q15_table()


def softmax_exp_q15_from_q8_8(delta: int) -> int:
    """Clamp one Q8.8 score delta to [-16,0] and return Q15 exp weight."""
    clipped = min(SOFTMAX_EXP_Q8_8_MAX, max(SOFTMAX_EXP_Q8_8_MIN, delta))
    return _SOFTMAX_EXP_Q15[clipped - SOFTMAX_EXP_Q8_8_MIN]


def align_power_of_two_code(code: int, source_exponent: int, target_exponent: int) -> int:
    """Align one signed integer code between power-of-two scales exactly."""
    shift = source_exponent - target_exponent
    if shift >= 0:
        return code << shift
    return round_div_ties_positive(code, 1 << (-shift))


def residual_add_activation_codes(
    left_code: int,
    left_exponent: int,
    right_code: int,
    right_exponent: int,
    output_exponent: int,
) -> int:
    """Align two activation codes in INT32, add, then clamp once to ±8191."""
    left = align_power_of_two_code(left_code, left_exponent, output_exponent)
    right = align_power_of_two_code(right_code, right_exponent, output_exponent)
    total = left + right
    return min(8191, max(-8191, total))




def _f32(value: float) -> float:
    """Round one Python float through IEEE-754 binary32."""
    import struct

    return struct.unpack(">f", struct.pack(">f", float(value)))[0]


def rmsnorm_requantize_q13(
    values: tuple[float, ...],
    gamma_q13: tuple[int, ...],
    output_exponent: int,
    epsilon: float = 1.0e-5,
) -> tuple[int, ...]:
    """CPU-FP32 RMSNorm with INT16 Q13 gamma, requantized to activation codes."""
    import math

    if not values or len(values) != len(gamma_q13):
        raise ValueError("values and gamma_q13 must be equal non-empty arrays")
    if not isinstance(output_exponent, int) or isinstance(output_exponent, bool):
        raise ValueError("output_exponent must be an integer")
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and positive")
    if any(code < -(1 << 15) or code > (1 << 15) - 1 for code in gamma_q13):
        raise ValueError("gamma_q13 values must fit signed int16")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("RMSNorm inputs must be finite")

    sum_squares = _f32(0.0)
    for value in values:
        sample = _f32(value)
        sum_squares = _f32(sum_squares + _f32(sample * sample))
    mean_square = _f32(sum_squares / _f32(float(len(values))))
    variance_term = _f32(mean_square + _f32(epsilon))
    inv_rms = _f32(1.0 / _f32(math.sqrt(variance_term)))
    output_scale = math.ldexp(1.0, output_exponent)

    result = []
    for value, gamma_code in zip(values, gamma_q13, strict=True):
        normalized = _f32(_f32(value) * inv_rms)
        gamma = _f32(gamma_code / 8192.0)
        scaled = _f32(normalized * gamma)
        code = int(math.floor(scaled / output_scale + 0.5))
        result.append(min(8191, max(-8191, code)))
    return tuple(result)

def attention_score_q8_8_from_codes(
    query_codes: tuple[int, ...],
    key_codes: tuple[int, ...],
    query_exponent: int,
    key_mantissa: int,
    key_exponent: int,
) -> int:
    """Convert one 64-wide quantized Q·K dot to a signed Q8.8 score.

    Query values use the activation power-of-two scale. Key values use the
    supplied positive Q15 mantissa and fixed learned head exponent. The
    architecture fixes head width at 64, so attention normalization is /8.
    """
    if len(query_codes) != 64 or len(key_codes) != 64:
        raise ValueError("F2 attention score requires exactly 64 Q/K codes")
    if any(code < -8191 or code > 8191 for code in query_codes):
        raise ValueError("query codes must be in [-8191, 8191]")
    if any(code < -127 or code > 127 for code in key_codes):
        raise ValueError("key codes must be in [-127, 127]")
    if not 1 <= key_mantissa <= 32767:
        raise ValueError("key mantissa must be in [1, 32767]")

    dot = sum(q * k for q, k in zip(query_codes, key_codes, strict=True))
    numerator = dot * key_mantissa
    exponent_sum = query_exponent + key_exponent
    denominator = 1024  # 32768 Q15 scale * sqrt(64) / 256 Q8.8 scale.
    if exponent_sum >= 0:
        numerator <<= exponent_sum
    else:
        denominator <<= -exponent_sum
    code = round_div_ties_positive(numerator, denominator)
    if not -(1 << 15) <= code <= (1 << 15) - 1:
        raise OverflowError("attention Q8.8 score does not fit signed 16 bits")
    return code


PROPOSAL_TANH_Q8_8_MIN = -(4 << 8)
PROPOSAL_TANH_Q8_8_MAX = 4 << 8


def proposal_tanh_q14_table() -> tuple[int, ...]:
    """Return F2 proposal tanh table derived from the doubled sigmoid LUT.

    Inputs are Q8.8 and clipped to [-4, 4], so doubling lands exactly in the
    existing sigmoid LUT's [-8, 8] domain. Subtracting the Q15 midpoint 16384
    maps sigmoid(0) exactly to Q14 zero; the result is then clamped to the
    recurrent proposal/state contract ±16383.
    """
    values = []
    for code in range(PROPOSAL_TANH_Q8_8_MIN, PROPOSAL_TANH_Q8_8_MAX + 1):
        sigmoid_code = sigmoid_q15_from_q8_8(2 * code)
        values.append(min(16383, max(-16383, sigmoid_code - 16384)))
    return tuple(values)


_PROPOSAL_TANH_Q14 = proposal_tanh_q14_table()


def proposal_tanh_q14_from_q8_8(logit: int) -> int:
    """Clamp one Q8.8 proposal logit to [-4,4] and return signed Q14 tanh."""
    clipped = min(PROPOSAL_TANH_Q8_8_MAX, max(PROPOSAL_TANH_Q8_8_MIN, logit))
    return _PROPOSAL_TANH_Q14[clipped - PROPOSAL_TANH_Q8_8_MIN]

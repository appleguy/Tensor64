"""Exact low-level quantization references for N64-native F2.

Scale/exponent selection is deliberately out of scope here. The architecture
contract makes that trainable/selected state. These helpers define exact
codebook, rounding, saturation, and offset-binary mapping once a scale is known.
"""

from __future__ import annotations

import math

from f2_numerics import round_div_ties_positive


ACTIVATION_CODE_MAX = 8191
ACTIVATION_CODE_MIN = -ACTIVATION_CODE_MAX

WEIGHT_CODE_RANGES = {
    4: (-8, 7, 8),
    2: (-2, 1, 2),
}


def _round_float_ties_positive(value: float) -> int:
    if not math.isfinite(value):
        raise ValueError("quantized value must be finite")
    return int(math.floor(value + 0.5))


def quantize_activation_with_exponent(value: float, exponent: int) -> int:
    """Quantize one block-floating activation for explicit 2**exponent scale."""
    if not isinstance(exponent, int) or isinstance(exponent, bool):
        raise ValueError("activation exponent must be an integer")
    code = _round_float_ties_positive(math.ldexp(value, -exponent))
    return min(ACTIVATION_CODE_MAX, max(ACTIVATION_CODE_MIN, code))


def dequantize_activation_with_exponent(code: int, exponent: int) -> float:
    if not isinstance(code, int) or isinstance(code, bool):
        raise ValueError("activation code must be an integer")
    if not ACTIVATION_CODE_MIN <= code <= ACTIVATION_CODE_MAX:
        raise ValueError("activation code is outside [-8191, 8191]")
    if not isinstance(exponent, int) or isinstance(exponent, bool):
        raise ValueError("activation exponent must be an integer")
    return math.ldexp(float(code), exponent)


def quantize_weight_signed(value: float, scale: float, bits: int) -> int:
    """Quantize one signed INT2/INT4 weight for a supplied positive row scale."""
    if bits not in WEIGHT_CODE_RANGES:
        raise ValueError("weight precision must be INT2 or INT4")
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("weight scale must be finite and positive")
    q_min, q_max, _ = WEIGHT_CODE_RANGES[bits]
    code = _round_float_ties_positive(value / scale)
    return min(q_max, max(q_min, code))


def signed_weight_to_offset_binary(code: int, bits: int) -> int:
    if bits not in WEIGHT_CODE_RANGES:
        raise ValueError("weight precision must be INT2 or INT4")
    q_min, q_max, offset = WEIGHT_CODE_RANGES[bits]
    if not isinstance(code, int) or isinstance(code, bool) or not q_min <= code <= q_max:
        raise ValueError(f"INT{bits} signed code is out of range")
    return code + offset


def offset_binary_to_signed_weight(code: int, bits: int) -> int:
    if bits not in WEIGHT_CODE_RANGES:
        raise ValueError("weight precision must be INT2 or INT4")
    q_min, q_max, offset = WEIGHT_CODE_RANGES[bits]
    u_max = (1 << bits) - 1
    if not isinstance(code, int) or isinstance(code, bool) or not 0 <= code <= u_max:
        raise ValueError(f"INT{bits} offset-binary code is out of range")
    signed = code - offset
    if not q_min <= signed <= q_max:
        raise AssertionError("offset-binary codebook invariant failed")
    return signed


def row_scale_from_q15(mantissa: int, exponent: int) -> float:
    """Decode s_r=(m_r/32768)*2**e from one tile row's metadata."""
    if (
        not isinstance(mantissa, int)
        or isinstance(mantissa, bool)
        or not 1 <= mantissa <= 32767
    ):
        raise ValueError("row-scale mantissa must be in [1, 32767]")
    if not isinstance(exponent, int) or isinstance(exponent, bool):
        raise ValueError("row-scale exponent must be an integer")
    return math.ldexp(mantissa / 32768.0, exponent)


def quantize_ratio_rational(
    numerator: int, denominator: int, q_min: int, q_max: int
) -> int:
    """Integer oracle using the same ties-positive rule without float."""
    rounded = round_div_ties_positive(numerator, denominator)
    return min(q_max, max(q_min, rounded))


def offset_binary_dot(
    codes: tuple[int, ...], activations: tuple[int, ...], bits: int
) -> int:
    """Return signed dot product through the target offset-binary identity."""
    if len(codes) != len(activations):
        raise ValueError("codes and activations must have equal length")
    if bits not in WEIGHT_CODE_RANGES:
        raise ValueError("weight precision must be INT2 or INT4")
    _, _, offset = WEIGHT_CODE_RANGES[bits]
    limit = 1 << bits
    if any(code < 0 or code >= limit for code in codes):
        raise ValueError("offset-binary code is outside the codebook")
    unsigned_dot = sum(code * value for code, value in zip(codes, activations))
    return unsigned_dot - offset * sum(activations)


def quantize_kv_int8(value: float, mantissa: int, exponent: int) -> int:
    """Quantize one K/V value using supplied Q15-mantissa scale metadata."""
    scale = row_scale_from_q15(mantissa, exponent)
    code = _round_float_ties_positive(value / scale)
    return min(127, max(-127, code))


def dequantize_kv_int8(code: int, mantissa: int, exponent: int) -> float:
    if not isinstance(code, int) or isinstance(code, bool) or not -127 <= code <= 127:
        raise ValueError("KV code must be a signed INT8 code in [-127, 127]")
    return code * row_scale_from_q15(mantissa, exponent)

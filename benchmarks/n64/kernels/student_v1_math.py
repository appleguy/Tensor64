"""Versioned high-precision scalar math for the host Student v1 reference."""

from __future__ import annotations

from decimal import Decimal, localcontext
import struct


MATH_VERSION = "student-v1-decimal-120-rational-rn32-v1"
_DECIMAL_PI = Decimal(
    "3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628034825342117067982148086513282306647"
)


def f32(value: float) -> float:
    return struct.unpack(">f", struct.pack(">f", value))[0]


def _round_ratio_even(numerator: int, denominator: int) -> int:
    q, r = divmod(numerator, denominator)
    twice = r * 2
    if twice > denominator or (twice == denominator and (q & 1)):
        q += 1
    return q


def _decimal_to_f32(value: Decimal) -> float:
    """Round a finite Decimal directly to IEEE binary32, ties to even."""
    numerator, denominator = value.as_integer_ratio()
    if numerator == 0:
        return 0.0
    sign = 0x80000000 if numerator < 0 else 0
    numerator = abs(numerator)
    exponent = numerator.bit_length() - denominator.bit_length()
    if exponent >= 0:
        if numerator < (denominator << exponent):
            exponent -= 1
    elif (numerator << -exponent) < denominator:
        exponent -= 1

    if exponent < -126:
        mantissa = _round_ratio_even(numerator << 149, denominator)
        if mantissa == 0:
            bits = sign
        elif mantissa >= (1 << 23):
            bits = sign | (1 << 23)
        else:
            bits = sign | mantissa
    else:
        shift = 23 - exponent
        if shift >= 0:
            mantissa = _round_ratio_even(numerator << shift, denominator)
        else:
            mantissa = _round_ratio_even(numerator, denominator << -shift)
        if mantissa >= (1 << 24):
            mantissa >>= 1
            exponent += 1
        if exponent > 127:
            bits = sign | 0x7F800000
        else:
            bits = sign | ((exponent + 127) << 23) | (mantissa - (1 << 23))
    return struct.unpack(">f", struct.pack(">I", bits))[0]


def _decimal(value: float) -> Decimal:
    return Decimal.from_float(f32(value))


def div_rn32(numerator: float, denominator: float) -> float:
    if denominator == 0.0:
        raise ZeroDivisionError("binary32 division by zero")
    with localcontext() as ctx:
        ctx.prec = 120
        return _decimal_to_f32(_decimal(numerator) / _decimal(denominator))


def sqrt_rn32(value: float) -> float:
    if value < 0.0:
        raise ValueError("square root of a negative binary32 value")
    with localcontext() as ctx:
        ctx.prec = 120
        return _decimal_to_f32(_decimal(value).sqrt())


def exp_rn32(value: float) -> float:
    with localcontext() as ctx:
        ctx.prec = 120
        return _decimal_to_f32(_decimal(value).exp())


def pow_rn32(base: float, exponent: float) -> float:
    if base <= 0.0:
        raise ValueError("this contract helper requires a positive base")
    with localcontext() as ctx:
        ctx.prec = 120
        power = _decimal(exponent) * _decimal(base).ln()
        return _decimal_to_f32(power.exp())


def sincos_rn32(value: float) -> tuple[float, float]:
    """Range-reduced Taylor sine/cosine with Decimal precision, rounded once."""
    with localcontext() as ctx:
        ctx.prec = 120
        x = _decimal(value)
        two_pi = _DECIMAL_PI * 2
        turns = (x / two_pi).to_integral_value(rounding="ROUND_HALF_EVEN")
        x -= turns * two_pi
        x2 = x * x
        sin_term = x
        sin_sum = x
        cos_term = Decimal(1)
        cos_sum = Decimal(1)
        for n in range(1, 90):
            sin_term = -(sin_term * x2) / Decimal((2 * n) * (2 * n + 1))
            cos_term = -(cos_term * x2) / Decimal((2 * n - 1) * (2 * n))
            sin_sum += sin_term
            cos_sum += cos_term
            if abs(sin_term) < Decimal("1e-115") and abs(cos_term) < Decimal("1e-115"):
                break
        return _decimal_to_f32(sin_sum), _decimal_to_f32(cos_sum)

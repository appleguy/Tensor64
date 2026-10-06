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

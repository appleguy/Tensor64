"""Experimental host-only integer top-1 gate; not the deployment ABI."""
import math
from fractions import Fraction

Q = 1 << 30


def rne_div(n, d):
    """Round a nonnegative integer quotient to nearest, ties to even."""
    q, r = divmod(n, d)
    return q + (2 * r > d or (2 * r == d and q & 1))


def gate(logits):
    """Return (lowest maximum index, Q0.30 selected gate).

    Inputs must be finite exact binary32 values. Difference and rounding to
    Q8.24 are exact; exp is approximated by ten rounded squarings of
    1 + delta/1024, in Q0.30. Differences <= -16 are clamped to zero.
    """
    import struct
    if not logits:
        raise ValueError('empty router')
    for x in logits:
        if not math.isfinite(x) or struct.unpack('>f', struct.pack('>f', x))[0] != x:
            raise ValueError('finite binary32 required')
    winner = max(range(len(logits)), key=lambda i: logits[i])
    maximum = Fraction.from_float(logits[winner])
    terms = []
    for x in logits:
        delta = maximum - Fraction.from_float(x)
        if delta >= 16:
            terms.append(0)
            continue
        delta_q24 = rne_div(delta.numerator << 24, delta.denominator)
        # Q30 / (1024 * Q24) = 1/16, with ties to even.
        value = Q - rne_div(delta_q24, 16)
        for _ in range(10):
            value = rne_div(value * value, Q)
        terms.append(value)
    return winner, rne_div(terms[winner] * Q, sum(terms))

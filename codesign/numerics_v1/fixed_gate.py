"""Exact integer emulation of fixed_gate.h, for CPU trainer/QAT experiments.

This is an isolated gate, not a QAT straight-through gradient or model change.
Inputs must already be signed Q8.8 codes; no float conversion is implied.
"""
from .gate_table import EXP_Q24


def exp_q24(delta):
    if not isinstance(delta, int) or isinstance(delta, bool) or delta < 0:
        raise ValueError('delta must be a nonnegative integer')
    if delta > 4096:
        return 0
    index, frac = divmod(delta, 16)
    a = EXP_Q24[index]
    b = EXP_Q24[min(index + 1, 256)]
    return ((16 - frac) * a + frac * b + 8) >> 4


def gate_q8(logits):
    values = tuple(logits)
    if not 1 <= len(values) <= 255 or any(type(v) is not int or not -32768 <= v <= 32767 for v in values):
        raise ValueError('one to 255 signed-16 logits required')
    best = max(range(len(values)), key=values.__getitem__)
    total = sum(exp_q24(values[best] - x) for x in values)
    return best, ((1 << 40) + total // 2) // total

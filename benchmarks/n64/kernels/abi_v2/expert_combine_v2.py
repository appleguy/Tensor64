"""Experimental binary32 token-major expert output combination."""
import math
import struct
from .expert_dispatch_v2 import dispatch


def f32(value):
    return struct.unpack('=f', struct.pack('=f', value))[0]


def combine(routes, weights, slots, num_experts, capacity):
    """Combine finite expert slot vectors, rounding each product and sum.

    slots is indexed [expert][capacity position][feature]. This candidate
    specifies ascending choice order and does not implement expert arithmetic.
    """
    assignments = dispatch(routes, num_experts, capacity)
    if len(weights) != len(routes) or len(slots) != num_experts:
        raise ValueError('shape mismatch')
    if any(len(w) != len(r) for w, r in zip(weights, routes)):
        raise ValueError('shape mismatch')
    if any(len(expert) != capacity for expert in slots):
        raise ValueError('shape mismatch')
    dimension = len(slots[0][0])
    if any(len(v) != dimension for expert in slots for v in expert):
        raise ValueError('shape mismatch')
    if any(not math.isfinite(float(v)) for row in weights for v in row) or any(
        not math.isfinite(float(v)) for expert in slots for row in expert for v in row
    ):
        raise ValueError('nonfinite input')
    result = [[0.0] * dimension for _ in routes]
    for token, choice, expert, position, keep in assignments:
        if keep:
            weight = f32(weights[token][choice])
            for j, value in enumerate(slots[expert][position]):
                product = f32(f32(value) * weight)
                result[token][j] = f32(result[token][j] + product)
    return result

"""Experimental HOST scalar bindings for the two-projection output head.

This is not a target implementation or an RSP oracle. Both matrices use the
existing proposed Q0.15 layout and complete 64-column groups.
"""
import struct
import numpy as np
from . import head_scalar_v2


def _quantize(bits):
    values = np.array([struct.unpack('=f', struct.pack('=I', x))[0] for x in bits], dtype=np.float32)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('invalid head input')
    maximum = max(np.float32(1e-8), np.max(np.abs(values)))
    scale = np.float32(maximum / np.float32(8191))
    inverse = np.float32(np.float32(1) / scale)
    codes = np.clip(np.rint((values * inverse).astype(np.float32)), -8191, 8191).astype(np.int16)
    return scale, codes


def bind(rows, cols, codes, scales, *, final):
    codes, scales = bytes(codes), bytes(scales)

    def operation(state, step, identity):
        if step is not None or identity is not None:
            raise ValueError('invalid head boundary')
        source = state['hidden_bits'] if not final else state['head_a_bits']
        if not source or any(len(row) != cols or any(type(x) is not int or not 0 <= x <= 0xffffffff for x in row) for row in source):
            raise ValueError('invalid head rows')
        outputs, tokens = [], []
        for row in source:
            scale, activation = _quantize(row)
            _, values, token = head_scalar_v2.head(rows, cols, codes, scales, activation, scale)
            outputs.append([struct.unpack('=I', struct.pack('=f', x))[0] for x in values])
            tokens.append(token)
        return {**state, **({'logit_bits': outputs, 'token_ids': tokens} if final else {'head_a_bits': outputs})}
    return operation

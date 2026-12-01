"""Experimental HOST scalar SwiGLU epilogue, not an accepted ABI."""
import math
import struct

def f32(x):
    try:
        return struct.unpack('=f', struct.pack('=f', x))[0]
    except OverflowError:
        raise ValueError('binary32 overflow') from None

def swiglu(gate, up, sigmoid):
    """Round sigmoid, gate*sigmoid, then that product*up to binary32."""
    if len(gate) != len(up): raise ValueError('shape mismatch')
    result = []
    for g, u in zip(gate, up):
        g, u = f32(g), f32(u)
        if not math.isfinite(g) or not math.isfinite(u): raise ValueError('nonfinite input')
        s = f32(sigmoid(g))
        if not math.isfinite(s) or not 0.0 <= s <= 1.0: raise ValueError('invalid sigmoid')
        a = f32(g * s)
        v = f32(a * u)
        if not math.isfinite(a) or not math.isfinite(v): raise ValueError('nonfinite output')
        result.append(v)
    return result

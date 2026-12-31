"""Turn a packed Q4 band's half-float trailers into the RSP's multipliers.

Each tile is 1,152 weight bytes, eight P scales and eight N scales. The new
trailer holds round(P * 2^e) and round(-N * 2^e) as big-endian signed 16-bit
values with one e per band, the largest that keeps every value in range. The
low bits of the last tile's P values spell e. Size and weights do not change.
"""
import math

import numpy as np

TILE, WEIGHTS, PEAK = 1184, 1152, 32766


def fold_band(band):
    """Return the band with multiplier trailers, and e."""
    if not band or len(band) % TILE:
        raise ValueError("not a whole number of Q4 tiles")
    tiles = np.frombuffer(bytearray(band), np.uint8).reshape(-1, TILE)
    scale = np.frombuffer(tiles[:, WEIGHTS:].tobytes(), ">f2").astype(np.float64).reshape(-1, 2, 8)
    if not np.isfinite(scale).all():
        raise ValueError("non-finite scale")
    peak = float(np.abs(scale).max())
    e = min(255, math.floor(math.log2(PEAK / peak))) if peak else 0
    if e < 0:
        raise ValueError("scale too large for 16 bits")
    code = np.rint(scale * 2.0 ** e).astype(np.int64)
    code[:, 1] *= -1
    bits = (e >> np.arange(8)) & 1
    last = code[-1, 0]
    last += np.where((last & 1) == bits, 0, np.where(scale[-1, 0] * 2.0 ** e >= last, 1, -1))
    tiles[:, WEIGHTS:] = np.frombuffer(code.astype(">i2").tobytes(), np.uint8).reshape(-1, 32)
    return tiles.tobytes(), e


# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c

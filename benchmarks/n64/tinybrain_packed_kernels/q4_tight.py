"""Q4 bands without the 32 bytes of multipliers at the end of each tile, and without loss.

A tile of q4_fold.py is 1,024 bytes of codes, 64 scale bytes, 64 min bytes and 16-bit
multipliers P[8], N[8]: 1,184 bytes. The scale and min bytes hold 6-bit numbers. Lane by lane,
the two spare bits of the eight scale bytes are the 16 bits of P, and those of the min bytes
are N, so a tile is 1,152 bytes. With b[g] the byte of group g,
    P = sum over g of (b[g] << 8) >> 2g, mod 2^16,
which q4_tight.S adds up in one multiply chain; pack() allows for the 6-bit numbers in it.
"""
import numpy as np

WIDE, TIGHT, CODES = 1184, 1152, 1024


def spread(number, want):
    """Bytes (n, 8 groups, 8 lanes) of 6-bit numbers with want (n, 8) in their spare bits."""
    if number.max() > 63:
        raise ValueError("a scale or min byte has no spare bits")
    number, shift = number.astype(np.uint32), 2 * np.arange(8)[None, :, None]
    rest = (want.astype(np.uint32) - ((number << 8) >> shift).sum(1)) & 0xffff
    return (number | ((rest[:, None] >> (14 - shift)) & 3) << 6).astype(np.uint8)


def total(data):
    shift = 2 * np.arange(8)[None, :, None]
    return (((data.astype(np.uint32) << 8) >> shift).sum(1) & 0xffff).astype(">u2")


def pack(raw):
    """The tiles of one or more folded bands, 1,152 bytes each."""
    wide = np.frombuffer(raw, np.uint8).reshape(-1, WIDE)
    out = wide[:, :TIGHT].copy()
    want = np.ascontiguousarray(wide[:, TIGHT:]).view(">u2").reshape(-1, 2, 8)
    for k in (0, 1):
        at = slice(CODES + 64 * k, CODES + 64 * k + 64)
        out[:, at] = spread(wide[:, at].reshape(-1, 8, 8), want[:, k]).reshape(-1, 64)
    if unpack(out.tobytes()) != bytes(raw):
        raise ValueError("the multipliers do not come back")
    return out.tobytes()


def unpack(data):
    tight = np.frombuffer(data, np.uint8).reshape(-1, TIGHT)
    out = np.empty((len(tight), WIDE), np.uint8)
    out[:, :TIGHT] = tight
    out[:, CODES:TIGHT] &= 63
    for k in (0, 1):
        part = tight[:, CODES + 64 * k:CODES + 64 * k + 64].reshape(-1, 8, 8)
        out[:, TIGHT + 16 * k:TIGHT + 16 * k + 16] = np.ascontiguousarray(total(part)).view(np.uint8).reshape(-1, 16)
    return out.tobytes()


# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c

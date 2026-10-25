#!/usr/bin/env python3
"""Independent Python reference for the lane-sum probe: rebuilds the four fixtures' weight image (port of fixture.h) and
the signature the vaddc accumulators v25/v26/v27 must hold after one tile. Not derived from the C sources at run time."""
from __future__ import annotations

WEIGHT = 0x400
NROWS, NCOLS = 32, 64


def weight_code(mode: int, r: int, c: int) -> int:
    if mode == 3:
        return 15
    return ((r * 7 + c * 11 + (r ^ c) * 3 + 5 + mode * 13) >> 1) & 15


def weight_image(mode: int) -> bytes:
    """The 1,024-byte tile at DMEM 0x400 as the ROM stores it."""
    buf = bytearray(1024)
    for r in range(NROWS):
        for c in range(NCOLS):
            n = weight_code(mode, r, c)
            off = (r // 8) * 256 + (c // 4) * 16 + (r % 8) * 2
            w = (buf[off] << 8) | buf[off + 1]
            shift = (c % 4) * 4
            w = (w & ~(15 << shift)) | (n << shift)
            buf[off], buf[off + 1] = w >> 8, w & 255
    return bytes(buf)


def lane_sums(tile: bytes) -> tuple[list[int], list[int], list[int]]:
    """(v25, v26, v27) lane sums mod 2^16: vector n -> v25 if n%4==0, v27 if n%4==2, else v26."""
    acc = {25: [0] * 8, 26: [0] * 8, 27: [0] * 8}
    for n in range(64):
        reg = {0: 25, 1: 26, 2: 27, 3: 26}[n % 4]
        for lane in range(8):
            acc[reg][lane] = (acc[reg][lane] + ((tile[16 * n + 2 * lane] << 8) | tile[16 * n + 2 * lane + 1])) & 0xFFFF
    return acc[25], acc[26], acc[27]


def signature_hex(mode: int) -> str:
    return "".join("%04x" % w for acc in lane_sums(weight_image(mode)) for w in acc)


def pack_signature(mode: int) -> list[int]:
    """Per-pack signature candidate: lane-wise sum of the three accumulators."""
    a, b, c = lane_sums(weight_image(mode))
    return [(x + y + z) & 0xFFFF for x, y, z in zip(a, b, c)]


if __name__ == "__main__":
    for m in range(4):
        print(m, signature_hex(m))

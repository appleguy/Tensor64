#!/usr/bin/env python3
"""Offline: regenerate the ROM's case data and test arithmetic models against logged outputs."""
import sys

ROWS, COLS = 128, 32
ORDER = [4, 0, 1, 2, 3, 5]


def gen():
    seed = 12345
    out = {}
    for c in ORDER:
        w = bytearray(ROWS * COLS)
        for i in range(ROWS * COLS):
            seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
            w[i] = (seed >> 24) & 0xFF if c == 0 else (0x80 if c == 1 else 0x7F if c == 2
                    else ((0x80 if (i & 1) else 0x7F) if c == 3 else 0 if c == 4
                          else (seed >> 20) & 0xFF))
        a = [0] * COLS
        for i in range(COLS):
            seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
            if c == 0:
                a[i] = ((seed >> 16) & 0xFFFF)
            elif c in (1, 2):
                a[i] = 0x8000
            elif c == 3:
                a[i] = 0x7FFF if (i & 1) else 0x8000
            elif c == 4:
                a[i] = 1234
            else:
                a[i] = ((seed >> 18) & 0x3FFF)
        s16 = lambda v: v - 0x10000 if v & 0x8000 else v
        s8 = lambda v: v - 0x100 if v & 0x80 else v
        out[c] = ([s8(v) for v in w], [s16(v) for v in a])
    return out


def s32(v):
    v &= 0xFFFFFFFF
    return v - 0x100000000 if v & 0x80000000 else v


def model_H(w, a, r):
    """high-byte widening: lane j holds code[j+8k]<<8, ACC = 256*P_j, out = sum_j (P_j>>8) mod 2^32"""
    tot = 0
    for j in range(8):
        p = sum(w[r * COLS + 8 * k + j] * a[8 * k + j] for k in range(4))
        tot += p >> 8
    return s32(tot)


def model_L(w, a, r):
    """low-byte widening: lane j = code, ACC = Q_j, out = sum_j (Q_j>>16)"""
    tot = 0
    for j in range(8):
        q = sum(w[r * COLS + 8 * k + j] * a[8 * k + j] for k in range(4))
        tot += q >> 16
    return s32(tot)


def ref256(w, a, r):
    dot = sum(a[k] * w[r * COLS + k] for k in range(COLS))
    return s32(dot * 256)


if __name__ == "__main__":
    data = gen()
    checks = [(0, 7, 2147472128), (0, 9, -2147468032), (0, 14, 2147462400),
              (5, 1, 2147455488), (5, 9, -2147436800), (5, 21, 2147475456)]
    for c, r, got in checks:
        w, a = data[c]
        print(f"case={c} row={r} got={got}")
        print(f"   ref256*={ref256(w, a, r)}  model_H(hi-byte)={model_H(w, a, r)}  model_L(lo-byte)={model_L(w, a, r)}")

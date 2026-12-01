#!/usr/bin/env python3
"""Which lane-shift set does the HEAD fold actually implement?

Model: per-lane 32-bit value v_j = 256*P_j split as (hi, md). Each fold stage adds
lane j and lane (j+o)%8 with VADDC carry into the hi lane of the same stage.
Print the resulting word for every (o1,o2,o3) in 1..4 lanes and match the logged got.
"""
import itertools
from model_check import gen, s32

ROWS, COLS = 128, 32
LOGGED = [(0, 7, 2147472128), (0, 9, -2147468032), (0, 14, 2147462400),
          (5, 1, 2147455488), (5, 9, -2147436800), (5, 21, 2147475456)]


def lanes(w, a, r):
    md, hi = [], []
    for j in range(8):
        p = sum(w[r * COLS + 8 * k + j] * a[8 * k + j] for k in range(4))
        v = (256 * p) & 0xFFFFFFFF
        md.append(v & 0xFFFF)
        h = (v >> 16) & 0xFFFF
        hi.append(h - 0x10000 if h & 0x8000 else h)
    return md, hi


def fold(md, hi, offs):
    for o in offs:
        nmd, nhi = [0] * 8, [0] * 8
        for j in range(8):
            s = md[j] + md[(j + o) % 8]
            nmd[j] = s & 0xFFFF
            carry = 1 if s > 0xFFFF else 0
            nhi[j] = (hi[j] + hi[(j + o) % 8] + carry) & 0xFFFF
        md, hi = nmd, nhi
    hi0 = hi[0] - 0x10000 if hi[0] & 0x8000 else hi[0]
    return s32((hi0 << 16) | md[0])


if __name__ == "__main__":
    data = gen()
    for offs in itertools.product((1, 2, 3, 4), repeat=3):
        hits = 0
        for c, r, got in LOGGED:
            w, a = data[c]
            md, hi = lanes(w, a, r)
            if fold(md, hi, offs) == got:
                hits += 1
        if hits:
            print(f"offsets={offs} matched {hits}/6")

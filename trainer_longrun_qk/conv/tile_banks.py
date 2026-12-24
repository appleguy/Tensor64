"""Grow the 3- and 4-word memory-table banks of an N1 Lightning checkpoint by tiling:
tile_banks.py IN.ckpt OUT.ckpt --o3 20 24 --o4 18 22      (log2 rows per bank: now, wanted)

A row is `hash & (rows - 1)` inside its bank, so a bank repeated 2**k times gives every n-gram the same row
contents it had before. The table and RowAdam's m, v, t are tiled the same way, any row width; everything else is
untouched, including checkpoint["n1"]["identity"] (the caller's lineage step). The two-word bank is exact: fixed.
Trainer side: T64_ENGRAM_O3_BITS / T64_ENGRAM_O4_BITS = the wanted bits.
Author: tensor64-engram (Claude Sonnet 5.6), session 01QMN4wbBYWEmHxxRqcNkhRG.
"""
import argparse
import os

import torch

PAIRS = 1 << 22
TABLE = "model.engram.rows.weight"


def sizes(o3_bits, o4_bits):
    return [PAIRS] + [1 << o3_bits] * 3 + [1 << o4_bits] * 4


def tile(x, old, new):
    return torch.cat([p.repeat(n // len(p), *([1] * (p.dim() - 1))) for p, n in zip(x.split(old, 0), new)])


def grow(c, o3, o4):
    old, new = sizes(o3[0], o4[0]), sizes(o3[1], o4[1])
    for holder, key in [(c["state_dict"], TABLE)] + [(c["n1"]["sparse"], k) for k in ("m", "v", "t")]:
        assert len(holder[key]) == sum(old), f"{key}: checkpoint has {len(holder[key])} rows, expected {sum(old)}"
        holder[key] = tile(holder[key], old, new)          # one tensor at a time: the old one can be freed
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--o3", type=int, nargs=2, default=(20, 20), metavar=("NOW", "WANTED"))
    ap.add_argument("--o4", type=int, nargs=2, default=(18, 18), metavar=("NOW", "WANTED"))
    a = ap.parse_args()
    assert a.o3[1] >= a.o3[0] and a.o4[1] >= a.o4[0] and not os.path.exists(a.dst), "banks only grow; new output file"
    c = grow(torch.load(a.src, map_location="cpu", mmap=True, weights_only=False), a.o3, a.o4)
    torch.save(c, a.dst + ".tmp")
    os.replace(a.dst + ".tmp", a.dst)
    print(f"rows {sum(sizes(a.o3[0], a.o4[0]))} -> {sum(sizes(a.o3[1], a.o4[1]))}; wrote {a.dst}")


if __name__ == "__main__":
    main()

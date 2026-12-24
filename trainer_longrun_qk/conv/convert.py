"""Convert a parent N1 Lightning checkpoint for the merged tree, all steps in one load, in the required order:
larger banks (4x = --o3-bits 22) -> 64-wide rows -> second read site -> learned lookup.

convert.py PARENT.ckpt CHILD.ckpt --l1 work/trainer_core/l1 [--o3-bits 22] [--o4-bits 18] [--width 64] [--site2 own|reuse] [--pkm] [--match]

Leave a flag out to skip that step. --pkm reads the child's T64_PKM* variables. T64_ENGRAM_HOST and T64_TOPK need no
conversion. checkpoint["n1"]["identity"] is left alone for the caller's lineage step. CHILD "-" converts and writes nothing.
Claude Sonnet 5.6 (tensor64-training-infra subagent).
"""
import argparse
import os

import torch

import add_pkm
import add_site2
import tile_banks
import widen_ckpt


def convert(c, l1=None, o3_bits=20, width=32, site2="", pkm=False, match=False, o4_bits=18):
    if (o3_bits, o4_bits) != (20, 18):
        c = tile_banks.grow(c, (20, o3_bits), (18, o4_bits))
    if width != 32:
        c = widen_ckpt.widen(c, width, match=match)
    if site2:
        c = add_site2.add(c, site2, match=match)
    if pkm:
        c = add_pkm.add(c, l1)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--l1", help="merged trainer_core/l1 (needed with --pkm)")
    ap.add_argument("--o3-bits", type=int, default=20)
    ap.add_argument("--o4-bits", type=int, default=18)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--site2", default="", choices=("", "reuse", "own"))
    ap.add_argument("--pkm", action="store_true")
    ap.add_argument("--match", action="store_true", help="new row values at each row's own rms")
    a = ap.parse_args()
    assert a.dst == "-" or not os.path.exists(a.dst), "output exists"
    c = torch.load(a.src, map_location="cpu", mmap=True, weights_only=False)
    c = convert(c, a.l1, a.o3_bits, a.width, a.site2, a.pkm, a.match, a.o4_bits)
    if a.dst != "-":
        torch.save(c, a.dst + ".tmp")
        os.replace(a.dst + ".tmp", a.dst)
    print(f"table {tuple(c['state_dict'][tile_banks.TABLE].shape)}; wrote {a.dst}")


if __name__ == "__main__":
    main()

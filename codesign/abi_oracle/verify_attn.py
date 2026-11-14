#!/usr/bin/env python3
"""Bit-exact attention+KV stage check vs the host C per-pass dumps: for every pos 0..255 and each of the 20 passes feed the
dumped stage input (embedding / previous post-layer x / post-Engram x, + step embedding) and compare post-attention x (kind 0).
usage: python3 verify_attn.py [--run DIR] [--build DIR] [--json OUT] [--maxpos N]"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent / 'dump'))
import read_dump, fp32, body_attn
F = np.float32
ROOT = Path('/Volumes/NVM/Tensor64-Private/working')
ap = argparse.ArgumentParser()
ap.add_argument('--run', type=Path, default=ROOT / 'abi-oracle-dumps-20261113/run')
ap.add_argument('--build', type=Path, default=Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2'))
ap.add_argument('--json', type=Path); ap.add_argument('--maxpos', type=int, default=256)
a = ap.parse_args()
W = fp32.Weights((a.build / 'oracle/weights_full.bin').read_bytes())
rows = (a.build / 'build/obj/fsroot/g3_rows.bin').read_bytes()
pr = (a.build / 'oracle/prompts.bin').read_bytes()
tokens = [int.from_bytes(pr[20 + 2 * i:22 + 2 * i], 'big') for i in range(128)]
x0, x1, x2, win = {}, {}, {}, {}
for kind, pos, g, r, l, arr in read_dump.records(a.run / 'trace.bin'):
    p = g * 4 + r * 2 + l
    if kind == 0: x0[pos, p] = arr
    elif kind == 1: x1[pos, p] = arr
    elif kind == 2: x2[pos] = arr
    elif kind == 14: win[pos] = int(arr[0])
for pos in range(128, 256):
    if pos - 1 in win: tokens.append(win[pos - 1])
kvs = [body_attn.KV() for _ in range(10)]
bad = []; checked = 0; byloop = {}
for pos in range(min(a.maxpos, 256)):
    for p in range(20):
        g, r, l = p // 4, p % 4 // 2, p % 2
        if p == 0: base = fp32.input_row(rows, tokens[pos])
        elif p == 1: base = x2[pos]
        else: base = x1[pos, p - 1]
        xin = base + W.step_embed[p]
        out = body_attn.attn_pass(W, kvs[g * 2 + l], g * 2 + l, xin, pos, r == 0)
        ok = np.array_equal(out.view(np.uint32), x0[pos, p].view(np.uint32)); checked += 1
        if not ok: bad.append((pos, p, int(np.sum(out.view(np.uint32) != x0[pos, p].view(np.uint32))), float(np.max(np.abs(out - x0[pos, p])))))
rep = dict(positions=min(a.maxpos, 256), passes_checked=checked, mismatches=len(bad), first_bad=bad[:8])
print(json.dumps(rep))
if a.json: a.json.write_text(json.dumps(rep, indent=1))

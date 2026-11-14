#!/usr/bin/env python3
"""Bit-exact Engram check vs host C dumps for every pos 0..255: dumped pre-Engram x (kind 6) -> oracle -> compare decoded rows (kind 9),
K|V q6 (kind 7) and post-Engram x (kind 2). usage: python3 verify_engram.py [--run DIR] [--build DIR] [--bank FILE] [--json OUT]"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent / 'dump'))
import read_dump, engram
ROOT = Path('/Volumes/NVM/Tensor64-Private/working')
ap = argparse.ArgumentParser()
ap.add_argument('--run', type=Path, default=ROOT / 'abi-oracle-dumps-20261113/run')
ap.add_argument('--build', type=Path, default=Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2'))
ap.add_argument('--bank', type=Path, default=ROOT / 'b-vi34-sft-rom/exp-e1/sol11_bank.bin'); ap.add_argument('--json', type=Path)
a = ap.parse_args()
st = engram.EngramState(np.memmap(a.bank, np.uint8, 'r'), (a.build / 'engram_kv_fused.bin').read_bytes(), (a.build / 'engram_norms.bin').read_bytes())
pr = (a.build / 'oracle/prompts.bin').read_bytes(); ids = [int.from_bytes(pr[20 + 2 * i:22 + 2 * i], 'big') for i in range(128)]
rec = {}; win = {}
for kind, pos, g, r, l, arr in read_dump.records(a.run / 'trace.bin'):
    if kind in (6, 7, 9, 2): rec[kind, pos] = arr
    elif kind == 14: win[pos] = int(arr[0])
ids += [win[p] for p in range(127, 255)]
u = lambda v: np.asarray(v).view(np.uint32) if np.asarray(v).dtype == np.float32 else np.asarray(v)
bad = {'rows': [], 'q6': [], 'x_after': []}
for pos in range(256):
    rows, _ = engram.lookup_rows(st, ids, pos)
    x, q6, gate = engram.engram_mix(rec[6, pos], rows, st)
    if not np.array_equal(u(rows), u(rec[9, pos])): bad['rows'].append(pos)
    if not np.array_equal(q6, rec[7, pos]): bad['q6'].append(pos)
    if not np.array_equal(u(x), u(rec[2, pos])): bad['x_after'].append(pos)
rep = dict(positions=256, mismatches={k: len(v) for k, v in bad.items()}, first_bad={k: v[:5] for k, v in bad.items()})
print(json.dumps(rep))
if a.json: a.json.write_text(json.dumps(rep, indent=1))

#!/usr/bin/env python3
"""Reader + acceptance checks for trace.bin written by abi_dump_probe (record layout in abi_dump.h).
check: python3 read_dump.py check --run DIR --expected expected-t75.txt [--cap b-wza2-t75-...-v2]"""
import argparse, json, zlib
from pathlib import Path
import numpy as np
KINDS = {0: 'post_attn_x', 1: 'post_layer_x', 2: 'post_engram_x', 3: 'shared_ffn', 4: 'routed_raw', 5: 'route_current[expert,gate_bits]',
         6: 'pre_engram_x', 7: 'engram_kv_q6[k512,v512]', 8: 'router_logits+gate (route for pos+1; group=initial, loop=argmax)',
         9: 'engram_decoded_rows', 11: 'final_hidden', 12: 'logits', 13: 'q6', 14: 'winner'}

def records(path):
    """Yield (kind,pos,group,loop,layer,array) in file order."""
    b = np.fromfile(path, np.uint8); i = 0
    while i < len(b):
        h = b[i:i + 32].view('<u4'); kind, pos, g, r, l, dt, n = (int(v) for v in h[:7]); i += 32
        a = b[i:i + 4 * n].view('<i4' if dt else '<f4'); i += 4 * n
        yield kind, pos, g, r, l, a

def crc_f(a): return zlib.crc32(np.asarray(a, '>f4').tobytes()) & 0xFFFFFFFF
def crc_i(a): return zlib.crc32(np.asarray(a, '>i4').tobytes()) & 0xFFFFFFFF

def check(run, expected, cap=None):
    rows = [ln.split() for ln in Path(expected).read_text().split('\n') if ln.strip()]
    fin = {}; eng = {}; counts = {}
    for kind, pos, g, r, l, a in records(run / 'trace.bin'):
        counts[kind] = counts.get(kind, 0) + 1
        if kind in (11, 12, 13, 14): fin.setdefault(pos, {})[kind] = a.copy()
        if kind in (6, 7, 2): eng.setdefault(pos, {})[kind] = a.copy()
    bad = []
    for s, row in enumerate(rows):
        pos = 127 + s; f = fin.get(pos); e = eng.get(pos)
        if f is None or e is None: bad.append((s, 'missing')); continue
        got = [int(f[14][0]), f'{crc_f(f[12]):08x}', f'{crc_f(e[6]):08x}', f'{crc_i(e[7][:512]):08x}', f'{crc_i(e[7][512:]):08x}', f'{crc_f(e[2]):08x}']
        want = [int(row[2])] + row[3:8]
        if got != want: bad.append((s, got, want))
    out = dict(steps_checked=len(rows), mismatches=bad[:5], n_mismatch=len(bad), record_counts={KINDS[k]: v for k, v in sorted(counts.items())}, cap_check={})
    if cap:
        for s in (0, 1):
            f = fin[127 + s]
            out['cap_check'][s] = dict(hidden=bool(np.array_equal(f[11], np.fromfile(cap / f'runtime.{s}.hidden', '<f4'))),
                q6=bool(np.array_equal(f[13], np.fromfile(cap / f'runtime.{s}.q6', '<i4'))),
                logits=bool(np.array_equal(f[12], np.fromfile(cap / f'runtime.{s}.logits', '<f4'))))
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['check']); ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--expected', type=Path, required=True); ap.add_argument('--cap', type=Path)
    a = ap.parse_args(); print(json.dumps(check(a.run, a.expected, a.cap), indent=1))

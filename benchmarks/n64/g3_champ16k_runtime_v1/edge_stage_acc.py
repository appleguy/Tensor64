#!/usr/bin/env python3
"""Reduce T64EDGE,STAGEACC lines (edge_capture.h G3_EDGE_STAGE_ACC) to ms/token per SOL5 stage.

CPU-observed: stage = innermost open stage on the main thread (other = outside any stage);
rsp_busy = time with a GEMV command enqueued (120) but not yet synced (121).
Usage: edge_stage_acc.py <guest_usb.log> <out.json>
"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from edge_trace import parse_token_events
from collections import defaultdict

TICKS_PER_MS = 46875.0
NAMES = ['EMBED','NORM','QUANT','GEMV','EPI','ROPE','KVSTORE','AQUANT','AKEY','ASOFT','AVAL','AFIN','ACT','HEAD','ARGMAX','ENGRAM',
         'attn_K_submit','attn_K_wait','attn_softmax_wcodes','attn_V_submit','attn_V_final_wait','attn_V_unpack_sum',
         'routing','expert_select','ring_PI_fence','quant_expert_in','shared_retire','ffn_gate_up_backend','expert_ffn_backend','token_end','s30','other']
PAT = re.compile(r'T64EDGE,STAGEACC,index=(\d+),stage=(\d+),ticks=(\d+),rsp_busy_ticks=(\d+)')

SHP = re.compile(r'T64EDGE,SHAPEACC,shape=(-?\d+),ticks=(\d+),rsp_busy_ticks=(\d+)')

def main(log, out):
    acc = defaultdict(lambda: [0, 0]); toks = set()
    for line in open(log, errors='replace'):
        m = PAT.search(line)
        if m:
            t, s, a, b = map(int, m.groups()); toks.add(t)
            acc[s][0] += a; acc[s][1] += b
    n = len(toks)
    text = open(log, errors='replace').read()
    shapes = parse_token_events(text)['matrices']
    mat = defaultdict(lambda: [0, 0])
    for m in SHP.finditer(text):
        k, a, b = map(int, m.groups())
        key = 'before first GEMV' if k < 0 else 'm%d %dx%d p%d' % tuple(shapes[k][x] for x in ('matrix','rows','cols','path')) if k in shapes else 'shape%d' % k
        mat[key][0] += a; mat[key][1] += b
    other_by_matrix = [{'after_or_during': k, 'ms': a/n/TICKS_PER_MS, 'rsp_busy_ms': b/n/TICKS_PER_MS, 'cpu_only_ms': (a-b)/n/TICKS_PER_MS} for k, (a, b) in sorted(mat.items(), key=lambda kv: -kv[1][0])]
    if not n: sys.exit('no STAGEACC lines')
    rows = []
    for s in sorted(acc):
        a, b = acc[s]
        rows.append({'stage': NAMES[s], 'ms_per_token': a/n/TICKS_PER_MS, 'rsp_busy_ms': b/n/TICKS_PER_MS, 'cpu_only_ms': (a-b)/n/TICKS_PER_MS})
    tot = {k: sum(r[k] for r in rows) for k in ('ms_per_token', 'rsp_busy_ms', 'cpu_only_ms')}
    json.dump({'tokens': n, 'stages': rows, 'total': tot, 'other_by_last_gemv_matrix': other_by_matrix}, open(out, 'w'), indent=1)
    print(f'tokens={n}')
    for r in rows: print(f"{r['stage']:8s} {r['ms_per_token']:8.2f} ms  rsp_busy {r['rsp_busy_ms']:8.2f}  cpu_only {r['cpu_only_ms']:8.2f}")
    for o in other_by_matrix: print(f"  other after/during {o['after_or_during']:22s} {o['ms']:7.2f} ms  rsp_busy {o['rsp_busy_ms']:7.2f}  cpu_only {o['cpu_only_ms']:7.2f}")
    print(f"{'total':8s} {tot['ms_per_token']:8.2f} ms  rsp_busy {tot['rsp_busy_ms']:8.2f}  cpu_only {tot['cpu_only_ms']:8.2f}")

if __name__ == '__main__': main(*sys.argv[1:3])

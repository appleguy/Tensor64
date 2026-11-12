#!/usr/bin/env python3
"""Reduce a T64EDGE token-event capture to per-matrix CPU-observed ms per token.

span  = GEMV enqueue -> sync completion (RSP command latency as the CPU sees it, includes CPU work done meanwhile)
gap   = sync completion -> next enqueue (CPU-only time between commands; the exposed CPU edge)
Not RSP execution time or PI bus edges (see edge_trace.py warning).
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from edge_trace import parse_token_events

TICKS = 46875000.0

def reduce(text):
    r = parse_token_events(text)
    shapes, toks = r['matrices'], r['tokens']
    span = defaultdict(float); cnt = defaultdict(int); gap = defaultdict(float)
    tot_span = tot_gap = tot_el = 0.0
    for t in toks:
        ev = [e for e in t['events'] if e['irq'] == 0 and e['event'] in (120, 121)]
        enq = {}; last_done = None; last_key = None
        for e in ev:
            if e['event'] == 120:
                if last_done is not None:
                    d = e['offset_ticks'] - last_done; gap[last_key] += d; tot_gap += d
                enq[e['id']] = (e['offset_ticks'], e['detail'])
            else:
                t0, sh = enq.pop(e['id']); s = shapes[sh]
                key = (s['matrix'], s['rows'], s['cols'], s['path'])
                d = e['offset_ticks'] - t0; span[key] += d; cnt[key] += 1; tot_span += d
                last_done, last_key = e['offset_ticks'], key
        tot_el += t['elapsed_ticks']
    n = len(toks); ms = lambda x: x / TICKS * 1000 / n
    rows = [dict(matrix=k[0], rows=k[1], cols=k[2], path=k[3], cmds_per_token=cnt[k] / n,
                 span_ms_per_token=ms(span[k]), gap_after_ms_per_token=ms(gap[k])) for k in sorted(span)]
    return dict(tokens=n, token_ms=ms(tot_el), span_ms=ms(tot_span), gap_ms=ms(tot_gap), matrices=rows)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('log', type=Path); ap.add_argument('out', type=Path)
    a = ap.parse_args(); res = reduce(a.log.read_text(errors='replace')); a.out.write_text(json.dumps(res, indent=1))
    print(f"tokens={res['tokens']} token_ms={res['token_ms']:.2f} span={res['span_ms']:.2f} gap={res['gap_ms']:.2f}")
    for m in res['matrices']:
        print(f"m{m['matrix']:<2} {m['rows']}x{m['cols']} p{m['path']} cmds/tok={m['cmds_per_token']:.1f} span={m['span_ms_per_token']:.2f} ms gap_after={m['gap_after_ms_per_token']:.2f} ms")

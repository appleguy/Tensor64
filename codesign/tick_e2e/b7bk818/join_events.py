#!/usr/bin/env python3
"""Join token-127 CPU event stamps (b-nt89) with RSP command windows per ROM layer.
usage: join_events.py <out.csv> <guest_usb.log> [<guest_usb.log> ...]   (stamp-ROM trace runs; per-run mean per row)
Windows: head (token start to first RSP command), L0..L9 (first command of layer to first of the next; each layer = 2 command blocks,
layer-start found by the 7-command FFN group signature as in place_cpu_only.py), tail_cmds (first tail command to last command end),
post (last command end to token end = token-127 post-processing). Columns per window: wall, command-window union, event ms by site and
count, uncovered (wall minus union(events, commands) = CPU compute outside every stamped event)."""
import csv, re, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'benchmarks/n64/g3_champ16k_runtime_v1'))
from rsp_clock_trace import parse_cpu_events

HZ = 46875000
ms = lambda t: t * 1000.0 / HZ
FFN = [128, 176, 176, 160, 160, 176, 160]
SITES = {('syncpoint_wait', 0): 'g3_prof_sp_wait', ('syncpoint_wait', 1): 'rspq_wait', ('syncpoint_wait', 2): 'tile_counter',
         ('syncpoint_wait', 3): 'w7_sp_wait', ('rsp_submit', 0): 'rspq_write', ('rsp_submit', 1): 'rspq_flush',
         ('cache_writeback', 0): 'wb', ('cache_writeback', 1): 'wbi'}
SITE_NAMES = sorted(SITES.values())
WINDOWS = ['head'] + ['L%d' % k for k in range(10)] + ['tail_cmds', 'post']


def union(spans):
    total, end = 0, None
    for a, b in sorted(spans):
        if end is None or a > end: total += b - a; end = b
        elif b > end: total += b - end; end = b
    return total


def clip(spans, lo, hi):
    return [(max(a, lo), min(b, hi)) for a, b in spans if b > lo and a < hi]


def layer_starts(groups):
    starts, prev = [], 0
    for i in range(len(groups) - 6):
        if groups[i:i + 7] == FFN:
            starts.append(prev); prev = i + 7
    starts.append(prev)
    # prefill-regime tokens (pos<127) run no logits/tail commands: no tail window, its start is the last command end
    return [starts[2 * k] for k in range(10)] + ([starts[20]] if len(starts) > 20 else [len(groups)])


def join(text):
    r = parse_cpu_events(text, HZ)
    o = r['origin_tick']
    cmds = [tuple(map(int, m)) for m in re.findall(r'T64RSPTRACE,COMMAND,index=\d+,start=(\d+),end=(\d+),groups=(\d+)', text)]
    c = [((a - o) & 0xffffffff, (b - o) & 0xffffffff, g) for a, b, g in cmds]
    first = layer_starts([x[2] for x in c])
    edges = [0] + [c[i][0] if i < len(c) else c[-1][1] for i in first] + [c[-1][1], r['token_ticks']]
    ev = [(iv['event'], SITES[(iv['event'], iv['arg'])], iv['start_ticks'], iv['start_ticks'] + iv['ticks']) for iv in r['intervals']]
    out = {}
    for w, name in enumerate(WINDOWS):
        lo, hi = edges[w], edges[w + 1]
        cw = clip([(a, b) for a, b, _ in c], lo, hi)
        mine = [(s, a, b) for _, s, a, b in ev if lo <= a < hi]
        row = {'wall_ms': ms(hi - lo), 'cmd_ms': ms(union(cw)), 'cmds': sum(lo <= a < hi for a, _, _ in c),
               'uncovered_ms': ms(hi - lo - union(cw + [(a, b) for _, a, b in mine]))}
        for s in SITE_NAMES:
            sel = [(a, b) for x, a, b in mine if x == s]
            row[s + '_n'] = len(sel); row[s + '_ms'] = ms(sum(b - a for a, b in sel))
        out[name] = row
    return out, r['token_ms']


def main():
    runs = [join(Path(p).read_text(errors='replace')) for p in sys.argv[2:]]
    cols = list(runs[0][0]['head'])
    with open(sys.argv[1], 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['window'] + cols)
        for name in WINDOWS:
            w.writerow([name] + [statistics.mean(r[0][name][k] for r in runs) for k in cols])
        w.writerow(['token_ms', statistics.mean(r[1] for r in runs)])


if __name__ == '__main__':
    main()

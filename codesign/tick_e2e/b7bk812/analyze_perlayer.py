#!/usr/bin/env python3
"""Per-layer RSP windows (trace) joined with per-layer PI busy bins (G3_BUSY_LAYER).
usage: analyze_perlayer.py <trace_raw_dir> <out.csv> <bins_divisor>
bins (per-layer: >>8 quantised, idle omitted) = [idle, rsp_wait only, pi_busy only, pi_busy+rsp_wait] ticks; pi_busy=b2+b3, overlap=b3."""
import re, sys
HZ = 46875000
d, out, div = sys.argv[1], sys.argv[2], float(sys.argv[3])
log = open(f'{d}/guest_usb.log', errors='replace').read()
tel = open(f'{d}/telemetry.txt', errors='replace').read()
cmds = [tuple(map(int, m)) for m in re.findall(r'^T64RSPTRACE,COMMAND,index=\d+,start=(\d+),end=(\d+),groups=(\d+)$', log, re.M)]
meta = re.search(r'COMMAND_META,count=(\d+),lost=(\d+)', log)
assert meta and int(meta[2]) == 0 and int(meta[1]) == len(cmds)
g = [c[2] for c in cmds]; dt = [(c[1] - c[0]) & 0xffffffff for c in cmds]
ffn = [128, 176, 176, 160, 160, 176, 160]
ends = [i + 7 for i in range(len(g) - 6) if g[i:i + 7] == ffn]
layers, prev = [], 0
for e in ends: layers.append((prev, e)); prev = e
layers.append((prev, len(g)))  # tail
lb = {int(a): [0] + [x << 8 for x in map(int, b.split(':'))] for a, b in re.findall(r'T64BENCH,BL,(\d+),([\d:]+)', tel)}  # ticks>>8, bins 1..3
agg = list(map(int, re.search(r'G3_BUSY_CHAIN,bins_ticks=(\d+):(\d+):(\d+):(\d+)', tel).groups()))
# ROM has E_LAYERS bins + tail; the trace splits each ROM layer into 2 command blocks (attention-side + FFN-side)
assert len(layers) == 2 * (len(lb) - 1) + 1, (len(lb), len(layers))
rows = [(str(k), layers[2*k][0], layers[2*k+1][1]) for k in range(len(lb) - 1)] + [('tail',) + layers[-1]]
ms = lambda t: t / div / HZ * 1e3
tot = [sum(lb[i][k] for i in lb) for k in range(1, 4)]
assert all(abs(t - a) <= 256 * len(lb) for t, a in zip(tot, agg[1:])), (tot, agg)
with open(out, 'w') as f:
    f.write('layer,commands,scaled_groups,rsp_cmd_window_ms,pi_busy_ms,overlap_ms\n')
    for n, (name, a, b) in enumerate(rows):
        f.write(f'{name},{b-a},{sum(g[a:b])},{sum(dt[a:b])/HZ*1e3:.3f},{ms(lb[n][2]+lb[n][3]):.3f},{ms(lb[n][3]):.3f}\n')
    f.write(f'token127_total,{len(g)},{sum(g)},{sum(dt)/HZ*1e3:.3f},{ms(agg[2]+agg[3]):.3f},{ms(agg[3]):.3f}\n')
print(len(layers) - 1, 'layers', sum(g), 'groups', 'bins_total_ms_raw', sum(agg) / HZ * 1e3, 'pi_ms', ms(agg[2] + agg[3]))

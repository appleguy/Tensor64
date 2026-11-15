#!/usr/bin/env python3
"""Per-layer scaled groups + RSP busy (CPU command windows, token pos 127) and aggregate PI/RSP bins.
usage: analyze.py <trace_raw_dir> <out.csv> [plain dirs...]"""
import re, sys, json
HZ = 46875000
d, out = sys.argv[1], sys.argv[2]
log = open(f'{d}/guest_usb.log', errors='replace').read()
cmds = [tuple(map(int, m)) for m in re.findall(r'^T64RSPTRACE,COMMAND,index=\d+,start=(\d+),end=(\d+),groups=(\d+)$', log, re.M)]
lost = re.search(r'COMMAND_META,count=(\d+),lost=(\d+)', log)
assert lost and int(lost[2]) == 0 and int(lost[1]) == len(cmds)
g = [c[2] for c in cmds]; dt = [(c[1] - c[0]) & 0xffffffff for c in cmds]
# layer = optional attention prefix + 7-command FFN block starting 128,176,176,160,160,176,160
ffn = [128, 176, 176, 160, 160, 176, 160]
ends = [i + 7 for i in range(len(g) - 6) if g[i:i + 7] == ffn]
layers, prev = [], 0
for e in ends: layers.append((prev, e)); prev = e
tail = (prev, len(g))  # lm-head / engram commands after last layer
rows = []
for n, (a, b) in enumerate(layers + [tail]):
    rows.append((str(n) if n < len(layers) else 'tail', b - a, sum(g[a:b]), sum(dt[a:b]) / HZ * 1e3))
tel = open(f'{d}/telemetry.txt', errors='replace').read()
bins = list(map(int, re.search(r'G3_BUSY_CHAIN,bins_ticks=(\d+):(\d+):(\d+):(\d+)', tel).groups()))
tok = int(re.search(r'G3_T75_SUMMARY,count=128,total_ticks=(\d+)', tel)[1])
with open(out, 'w') as f:
    f.write('layer,commands,scaled_groups,rsp_cmd_window_ms,pi_busy_ms,overlap_ms\n')
    for r in rows: f.write(f'{r[0]},{r[1]},{r[2]},{r[3]:.3f},NA,NA\n')
    f.write(f'token127_total,{len(g)},{sum(g)},{sum(dt)/HZ*1e3:.3f},NA,NA\n')
    s = sum(bins)
    # aggregate over the 128 timed tokens (not per-layer): bins = [idle, rsp_wait only, pi_busy only, pi_busy+rsp_wait]
    f.write(f'agg128_per_token_ms,,,{(bins[1]+bins[3])/128/HZ*1e3:.3f},{(bins[2]+bins[3])/128/HZ*1e3:.3f},{bins[3]/128/HZ*1e3:.3f}\n')
print(len(layers), 'layers', sum(g), 'groups', 'tail', tail, 'bins', bins)

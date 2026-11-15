#!/usr/bin/env python3
"""Place the CPU-only time per ROM layer: per-group RSP command stamps (raw-5-u/guest_usb.log, token 127) x token127_perlayer.csv.
usage: place_cpu_only.py <guest_usb.log> <token127_perlayer.csv> <telemetry.txt of a per-layer run>   (prints JSON)"""
import json, re, sys
from codesign.event_sim.observed_overlap import HZ, cpu_only_per_layer, layer_wait_only_ms, load_layer_csv

log = open(sys.argv[1], errors='replace').read()
c = [tuple(map(int, m)) for m in re.findall(r'COMMAND,index=\d+,start=(\d+),end=(\d+),groups=(\d+)', log)]
g = [x[2] for x in c]
ffn = [128, 176, 176, 160, 160, 176, 160]
starts, prev = [], 0
for i in range(len(g) - 6):
    if g[i:i + 7] == ffn:
        starts.append(prev); prev = i + 7
starts.append(prev)
first = [starts[2 * k] for k in range(10)] + [starts[20]]
ms = lambda t: (t & 0xffffffff) / HZ * 1e3
spans = {k: ms(c[first[k + 1]][0] - c[first[k]][0]) for k in range(10)}
spans['tail'] = ms(c[-1][1] - c[first[10]][0])
csv = load_layer_csv(sys.argv[2])
cpu = cpu_only_per_layer(spans, csv, layer_wait_only_ms(open(sys.argv[3], errors="replace").read()))
print(json.dumps({'span_ms': spans, 'cpu_only_ms': cpu, 'cpu_only_sum_ms': sum(cpu.values())}, default=str, indent=1))

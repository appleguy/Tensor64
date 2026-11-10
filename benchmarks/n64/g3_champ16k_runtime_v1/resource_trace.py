#!/usr/bin/env python3
"""Convert opt-in T64SAMPLE USB records to a sampled Perfetto timeline.

Instant samples, not durations: transitions between samples and short commands
can be missed. CPU-not-wait is not CPU utilization. Preserve raw USB log.
"""
import argparse
import json
from pathlib import Path
import re


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('log', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    text = a.log.read_text(errors='replace')
    meta = re.search(r'T64SAMPLE,META,period_us=(\d+),trace_token=(\d+),n=(\d+),dropped=(\d+)', text)
    if not meta:
        raise SystemExit('sample metadata missing')
    period, token, expected, dropped = map(int, meta.groups())
    samples = [tuple(map(int, m)) for m in re.findall(r'T64SAMPLE,TRACE,tick=(\d+),state=(\d+),layer=(\d+),stage=(\d+)', text)]
    bins = [(int(t), [int(x) for x in values.lstrip(',').split(',')]) for t, values in
            re.findall(r'T64SAMPLE,BINS,t=(\d+)((?:,\d+){16})', text)]
    # Capturing an incomplete receipt must not silently produce a timeline.
    if len(samples) != expected or dropped or len(bins) != 128 or any(len(row) != 16 for _, row in bins):
        raise SystemExit(f'incomplete sample: trace={len(samples)}/{expected} dropped={dropped} bins={len(bins)}/128')
    if not samples:
        raise SystemExit('sample trace empty')
    base = samples[0][0]
    events = []
    names = ('PI bus busy', 'RSP marked command', 'SP DMA busy', 'CPU not instrumented RSP wait')
    for tick, state, layer, stage in samples:
        elapsed = (tick - base) & 0xffffffff
        for bit, name in enumerate(names):
            events.append({'name': name, 'cat': 'sample', 'ph': 'i', 's': 't', 'pid': 1,
                           'tid': bit, 'ts': elapsed * 1000000 / 46875000,
                           'args': {'observed': bool(state & (1 << bit)), 'layer': layer, 'stage': stage}})
    a.output.write_text(json.dumps({'traceEvents': events, 'displayTimeUnit': 'ms',
        'metadata': {'method': 'CPU timer ISR sampling RSP SIG0, SP DMA and PI status',
                     'period_us': period, 'token': token, 'ticks_per_sec': 46875000,
                     'warning': 'point samples; missed short events and interrupt jitter; CPU-not-wait is not CPU busy',
                     'per_token_state_samples': dict(bins)}}, separators=(',', ':')) + '\n')
    print(f'wrote {len(samples)} point samples, {len(bins)} token histograms to {a.output}')

if __name__ == '__main__':
    main()

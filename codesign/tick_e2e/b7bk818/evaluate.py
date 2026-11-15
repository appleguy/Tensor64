#!/usr/bin/env python3
"""b-7bk.8.14 r9: replay residuals with opt-in CPU event prices, modeled vs measured stall, uncovered-time split (prints JSON).
usage: evaluate.py [out.json]   (kv 255 = token 127 for the per-window split; physical cadences 776.7/777.1/801.6 at kv 135.5/191.5/247.5)"""
import json, os, sys
from collections import defaultdict
from codesign.tick_e2e.compare_pi_timeline import replay_phases
from codesign.tick_e2e.cpu_event_pricing import (SITE_OF_OP, TICKS_PER_MS, load_layers, measured_stall_ms, stall_ms_by_window, window_of)

PHYS = {135.5: 776.7, 191.5: 777.1, 247.5: 801.6}
PI_OBS = 715.77   # token127_perlayer.csv PI sum
STAMPED = set(SITE_OF_OP)
layers = load_layers()


def run(kv, profile, events, hp=False):
    _, x = replay_phases(False, kv, poll_mode='both', observed_pi_busy_ms=PI_OBS, group_profile=profile, cpu_events=events, head_post=hp)
    return x


def split(x):
    """Per window: Tick-priced CPU compute (stamped ops excluded) by operation vs observed uncovered time."""
    ev = {e.id: e for e in x['graph'].events}
    by = defaultdict(lambda: defaultdict(float))
    zero = defaultdict(int)
    for i, s in x['spans'].items():
        w = window_of(i) if i.startswith('t1.') and 'cpu' in s.resources else None
        if w is None or ev[i].operation in STAMPED:
            continue
        by[w][ev[i].operation] += (s.end - s.start) / TICKS_PER_MS
        zero[ev[i].operation] += x['prices'][i].value == 0 and ev[i].operation not in ()
    out = {}
    for w, r in layers.items():
        priced = sum(by[w].values())
        out[w] = {'observed_uncovered_ms': r['uncovered_ms'], 'tick_priced_compute_ms': priced,
                  'unpriced_ms': r['uncovered_ms'] - priced, 'tick_by_op': dict(by[w])}
    return out, {k: v for k, v in zero.items() if v}


res = {'physical': PHYS, 'measured_stall_ms': sum(measured_stall_ms(layers).values()), 'kv': {}}
for kv in [float(k) for k in os.environ['KV'].split(',')] if 'KV' in os.environ else list(PHYS) + [255.0]:
    for profile in ('lower', 'upper'):
        for events, hp in ((False, False), (True, False), (True, True)):
            if kv == 255.0 and (profile == 'upper' or not events):
                continue
            x = run(kv, profile, events, hp)
            ev = x['graph'].events
            st = stall_ms_by_window(x['spans'], ev)
            row = {'cadence_ms': x['cadence_ms'], 'modeled_cpu_idle_ms': x['cadence_ms'] - sum(v['cpu_busy_ms'] for v in st.values())}
            if kv in PHYS:
                row['residual_ms'] = PHYS[kv] - x['cadence_ms']; row['residual_pct'] = 100 * row['residual_ms'] / PHYS[kv]
            if kv == 255.0:
                row['stall_by_window'] = st
                row['split'], row['zero_priced_ops'] = split(x)
            res['kv'][f'{kv}/{profile}/events={events}' + ('/head_post' if hp else '')] = row
            print(kv, profile, events, hp, round(x['cadence_ms'], 2), flush=True)
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else '/dev/stdout', 'w'), indent=1)

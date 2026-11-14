"""Per-pass replay span vs the console pass-probe wall (PASS_PROBE_SUMMARY.json), FIFO and id-tie PI arbitration.

Replay pass span = first start .. last end of t1.pNN.* events, relative to the start of ring load 2 (the load in
flight at token entry in the capture). Probe pass wall = pass-begin to next pass-begin (CPU-observed). The probe run's own
token cadence is perturbed upward (794..896 ms vs 778..810 clean lever8), so walls are an upper estimate.
Run with the repo venv (simpy): PYTHONPATH=. .venv/bin/python -m codesign.tick_e2e.pass_compare
"""
import json
import re
from pathlib import Path

from . import compare_pi_timeline as c
from . import replay as R
from .token_triage import TICKS_PER_MS

import os
import sys
ENTRY_GATE = os.environ.get('ENTRY_GATE') == '1'
MODES = [m if m in ('input_first',) else m == 'fifo' for m in (sys.argv[1:] or ['fifo', 'idtie'])]
SUMMARY = Path(__file__).with_name('PASS_PROBE_SUMMARY.json')


def replay_passes(fifo, kv):
    cap = {}
    orig = R.replay
    R.replay = lambda *a, **k: cap.setdefault('s', orig(*a, **k))
    try:
        rows, extra = c.replay_phases(fifo, kv, True, entry_gate=ENTRY_GATE)
    finally:
        R.replay = orig
    by = {s.event_id: s for s in cap['s']}
    l2 = by['t1.load02.shared'].start
    span = {}
    for i, s in by.items():
        m = re.match(r't1\.p(\d+)\.', i)
        if m:
            f = span.setdefault(int(m.group(1)), [s.start, s.end])
            f[0], f[1] = min(f[0], s.start), max(f[1], s.end)
    l3 = by['t1.load03.shared'].start
    return ({p: ((a - l2) / TICKS_PER_MS, (b - l2) / TICKS_PER_MS) for p, (a, b) in sorted(span.items())},
            extra['cadence_ms'], (l3 - by['t1.load02.expert'].end) / TICKS_PER_MS)


def main():
    probe = json.loads(SUMMARY.read_text())
    out = {}
    for kv, win in ((135.5, 'w0'), (191.5, 'w4'), (247.5, 'w7')):
        phys = {int(p): v['wall_ms'] for p, v in probe['passes'][win].items()}
        for fifo in MODES:
            sp, cad, gap = replay_passes(fifo, kv)
            rows = {p: {'replay_ms': round(b - a, 1), 'phys_wall_ms': round(phys[p], 1)} for p, (a, b) in sp.items() if p in phys}
            out[f'kv{kv}_{fifo if isinstance(fifo, str) else ("fifo" if fifo else "idtie")}'] = {
                'cadence_ms': round(cad, 1), 'gap_load2_to_load3_ms': round(gap, 1),
                'pass0_start_ms_after_load2_issue': round(sp[0][0], 1), 'passes': rows}
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

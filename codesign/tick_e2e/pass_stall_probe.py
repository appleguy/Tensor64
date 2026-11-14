"""r3 light pass-probe (rom-passprobe-v5-pad0) walls vs the poll-fenced FIFO replay, plus the per-window ABBA cadence gate.

Reads raw ABBA output dirs (A1,B1,B2,A2: result.json + guest_usb.log). Observation only: nothing here is a price.
Run with the repo venv: PYTHONPATH=. .venv/bin/python -m codesign.tick_e2e.pass_stall_probe <abba_root>
"""
import json
import re
import sys
from pathlib import Path

from .pass_probe import parse

KV_WIN = ((135.5, 0, 8), (191.5, 4, 72), (247.5, 7, 120))  # kv, 16-token window, a token inside it
POST_TOKEN_MS = 52.0  # sum(20 pass walls) - window cadence: post-token SD/CRC/sampler tail booked in pass 19 (r3: 51.5..54.6)


def window_cadence(result):
    t = result['tokens']
    hz = int(t[0]['ticks_per_sec'])
    return [sum(int(x['total_ticks']) for x in t[16 * w:16 * w + 16]) / 16 / hz * 1e3 for w in range(8)]


def gate(a, b):
    """Per-window % difference of probe arm b vs clean arm a."""
    return [100 * (y / x - 1) for x, y in zip(a, b)]


def excess(phys_wall, replay_span):
    """Physical pass wall minus replay pass span, per pass (pass 19 has no replay span: it holds the post-token tail)."""
    return {p: round(phys_wall[p] - replay_span[p], 1) for p in replay_span}


def replay_spans(kv):
    from . import compare_pi_timeline as c, replay as R
    from .token_triage import TICKS_PER_MS
    cap, orig = {}, R.replay
    R.replay = lambda *a, **k: cap.setdefault('s', orig(*a, **k))
    try:
        c.replay_phases(True, kv, True, poll_mode='both')
    finally:
        R.replay = orig
    by = {s.event_id: s for s in cap['s']}
    beg = {}
    for i, s in by.items():
        m = re.match(r't1\.p(\d+)\.', i)
        if m:
            beg[int(m.group(1))] = min(beg.get(int(m.group(1)), 1e30), s.start)
    return {p: (beg[p + 1] - beg[p]) / TICKS_PER_MS for p in range(19)}


def main(root):
    root = Path(root)
    res = {r: json.loads((root / r / 'result.json').read_text()) for r in ('A1', 'B1', 'B2', 'A2') if (root / r / 'result.json').exists()}
    cad = {r: window_cadence(v) for r, v in res.items()}
    out = {'cadence_ms': {r: [round(x, 1) for x in v] for r, v in cad.items()},
           'gate_pct': {f'{b}/{a}': [round(x, 2) for x in gate(cad[a], cad[b])] for a in ('A1', 'A2') for b in ('B1', 'B2') if a in cad}}
    passes, pi = parse((root / 'B1' / 'guest_usb.log').read_text(errors='replace'))
    for kv, w, tok in KV_WIN:
        wall = {p: passes[(w, p)]['wall_ms'] for p in range(20)}
        sp = replay_spans(kv)
        ev = pi[tok]['events']
        out[f'kv{kv}'] = {'phys_wall_ms': {p: round(v, 1) for p, v in wall.items()},
                          'replay_span_ms': {p: round(v, 1) for p, v in sp.items()},
                          'excess_ms': excess(wall, sp),
                          'sum_walls_minus_cadence_ms': round(sum(wall.values()) - cad['B1'][w], 1),
                          'load03_issue_after_load02_done_ms': round(ev[2][2] - ev[1][2], 1),
                          'pass0_begin_after_load02_issue_ms': round(pi[tok]['first_pass_off_ms'] - ev[0][2], 1)}
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])

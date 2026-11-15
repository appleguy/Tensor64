"""Opt-in per-layer pricing of the b-nt89 token-127 CPU event stamps (replay_phases(cpu_events=True)).

rsp_submit (rspq_write/rspq_flush) and cache writeback (wb/wbi) are CPU costs: each ROM layer's observed stamped time
(b7bk818/token127_event_layers.csv, from join_events.py) is divided over the graph events of the same operation in that
layer, so a layer's total is its observed count x observed unit time, never a per-kv constant or fitted residual.
Syncpoint/tile-counter waits are NOT priced: they are stall that the replay must produce from dependencies
(stall_ms_by_window compares the replayed CPU idle time to the measured waits). Stamp overhead is inside each interval.
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from .inventory import Quantity

CSV = Path(__file__).with_name('b7bk818') / 'token127_event_layers.csv'
TICKS_PER_MS = 46875.0
SITE_OF_OP = {'rsp_submit': 'rspq_write', 'rsp_flush': 'rspq_flush', 'cache_writeback': 'wb', 'cache_writeback_invalidate': 'wbi'}
STALL_SITES = ('g3_prof_sp_wait', 'rspq_wait', 'tile_counter', 'w7_sp_wait')
POST = ('logits_and_argmax', 'sample_t75', 'history_observe', 'runtime_end', 'router_input', 'router_next',
        'next_routes_published')


def load_layers(path=CSV) -> dict:
    rows = list(csv.reader(open(path)))
    return {r[0]: dict(zip(rows[0][1:], map(float, r[1:]))) for r in rows[1:] if r[0] != 'token_ms'}


def window_of(event_id: str):
    """ROM-layer window of a graph event id (tN.pPP.* -> L(PP//2), tN.loadKK.* -> LKK, token.* -> head/tail_cmds/post)."""
    m = re.fullmatch(r't\d\.p(\d\d)\..*', event_id) or re.fullmatch(r't\d\.load(\d\d)\..*', event_id)
    if m:
        return 'L%d' % (int(m.group(1)) // (2 if '.load' not in event_id else 1))
    if not re.match(r't\d\.token\.', event_id):
        return None
    name = event_id.split('.', 2)[2]
    if name.startswith('engram_'):
        return 'L0'   # engram_real runs at layer-pass 1 start (sd_pass1_ready), inside the first layer's command window
    if name == 'sd_token_start' or name.startswith('input_'):
        return 'head'
    return 'post' if name in POST else 'tail_cmds'


def price_events(events, prices, layers=None):
    """prices with rsp_submit/flush and cache writeback events repriced to the observed per-window stamped time."""
    layers = layers or load_layers()
    groups = defaultdict(list)
    for e in events:
        site = SITE_OF_OP.get(e.operation)
        w = window_of(e.id) if site and e.resources == ('cpu',) else None
        if w and e.id in prices:
            groups[(e.id[:2], w, site)].append(e.id)
    out = dict(prices)
    for (_, w, site), ids in groups.items():
        ticks = layers[w][site + '_ms'] * TICKS_PER_MS
        for i, v in zip(ids, _split(round(ticks), len(ids))):
            out[i] = Quantity(v, 'cp0_tick', 'MEASURED-PHYS', 'codesign/tick_e2e/b7bk818/token127_event_layers.csv',
                              '%s %s, observed %d stamps in token 127 spread over %d graph events' % (w, site, layers[w][site + '_n'], len(ids)),
                              'token 127 only, stamp overhead included; per-window total preserved')
    return out


def _split(total, n):
    q, r = divmod(total, n)
    return [q + (k < r) for k in range(n)]


def stall_ms_by_window(spans, events, token_prefix='t1.'):
    """Replayed CPU-idle ms per window (window wall from first-start of its events, minus CPU busy inside it) for comparison with
    the measured syncpoint waits; keys also carry the measured side from the layer csv via compare_stall()."""
    lo, hi, busy = {}, {}, defaultdict(int)
    for i, s in spans.items():
        w = window_of(i) if i.startswith(token_prefix) and '.load' not in i else None   # ring loads run ahead of their layer
        if w is None:
            continue
        lo[w] = min(lo.get(w, s.start), s.start); hi[w] = max(hi.get(w, s.end), s.end)
        if 'cpu' in s.resources:
            busy[w] += s.end - s.start
    return {w: {'wall_ms': (hi[w] - lo[w]) / TICKS_PER_MS, 'cpu_busy_ms': busy[w] / TICKS_PER_MS,
                'idle_ms': (hi[w] - lo[w] - busy[w]) / TICKS_PER_MS} for w in lo}


def measured_stall_ms(layers=None) -> dict:
    layers = layers or load_layers()
    return {w: sum(r[s + '_ms'] for s in STALL_SITES) for w, r in layers.items()}

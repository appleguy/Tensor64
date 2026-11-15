"""Opt-in token-127 CPU-op stamp prices for the G3 replay (no residual fit).

Uses ABBA r2/r3 trace stamps in console_probe_calibration.json. Each charge
is derived from observed intervals, never a KV slope. Engram and rank-head
brackets contain RSP commands; saved trace intervals isolate their CPU-only
remainders by subtracting already-priced nested work (including argmax).
CRC/status/guard/heap events occur outside total_ticks and are never charged.
"""
from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from .event_ir import Event
from .inventory import Quantity

CALIBRATION_PATH = Path(__file__).with_name('console_probe_calibration.json')
SRC = 'codesign/tick_e2e/console_probe_calibration.json:cpu_ops_token127'
GUEST = 'benchmarks/n64/'
# Key: token event suffix. Each op appears ONCE (nested wrappers excluded).
EVENT_OPS = {
    'sd_token_start': ('head_sd_token_start',),
    'input_decode': ('head_input_decode', 'head_route_handoff'),
    'router_next': ('router',),   # includes router_input, no separately timed subspan
    'next_routes_published': ('route_publish',),
    'engram_cpu': ('engram',),    # CPU-exclusive remainder of the composite stamp
    'runtime_end': ('token_end',),
    'final_norm_quant': ('post_final_norm',),
    'logits_and_argmax': ('post_logits_argmax',),  # nested within post_logits_head, NOT additive
    'history_observe': ('sampler_observe',),
}
GUEST_SOURCES = {
    'sd_token_start': GUEST + 'heldout_x5_v6/x5v6_main.c:sd_token_start',
    'input_decode': GUEST + 'g3_champ16k_runtime_v1/guest_binding.h:g3_read_input',
    'router_next': GUEST + 'g3_champ16k_runtime_v1/trained_router.h:g3_trained_route',
    'next_routes_published': GUEST + 'g3_champ16k_runtime_v1/stage_trained_router.py:stage',
    'engram_cpu': GUEST + 'heldout_x5_v6/x5v6_main.c:engram_real',
    'runtime_end': GUEST + 'heldout_x5_v6/x5v6_main.c:stream_token_end',
    'final_norm_quant': GUEST + 'g3_champ16k_runtime_v1/stage_decoder.py:stage',
    'logits_and_argmax': GUEST + 'g3_champ16k_runtime_v1/rank_head.h:g3_rank_head',
    'head_rank_quant': GUEST + 'g3_champ16k_runtime_v1/rank_head.h:g3_rank_head',
    'history_observe': GUEST + 'g3_champ16k_runtime_v1/t75_sampler.c:t64_t75_select',
}
# Both nested brackets and operations outside the elapsed token are excluded.
EXCLUDED_OPS = {
    'post_logits_head',  # covers RSP rank-a, rank-b and nested argmax
    'sampler_select',  # token.sample_t75 already has its own measured 6.40 ms
    'post_logits_crc', 'post_status_update', 'post_guard_check', 'post_heap_sample_aux',
}


def console_op_ticks():
    """Return event suffix -> (integer CP0 Count ticks, evidence basis)."""
    calibration = json.loads(CALIBRATION_PATH.read_text())
    hz = Fraction(str(calibration['ticks_per_ms']))
    ops = {r['op']: r for r in calibration['cpu_ops_token127'] if r['group'] in ('head', 'mid', 'post')}
    assigned = [op for names in EVENT_OPS.values() for op in names]
    if len(set(assigned)) != len(assigned) or set(ops) != set(assigned) | EXCLUDED_OPS:
        raise ValueError('token-127 CPU op mapping drift: check composite and outside-elapsed stamps')
    exclusive = calibration['cpu_ops_token127_exclusive']
    if exclusive['runs'] != 2 or exclusive['kv_dependent'] is not False:
        raise ValueError('CPU-only overlap evidence must be two kv-invariant trace runs')
    out = {}
    for suffix, names in EVENT_OPS.items():
        if any(ops[name]['count'] != 1 for name in names):
            raise ValueError('CPU op stamp must represent exactly one call per token')
        ms = sum((Fraction(str(ops[name]['total_ms'])) for name in names), Fraction())
        detail = ','.join(names) + '; guest ' + GUEST_SOURCES[suffix]
        if suffix == 'engram_cpu':
            ms = Fraction(str(exclusive['engram_cpu_exclusive_ms']))
            detail += '; CPU-only remainder after subtracting nested RSP commands and priced CPU stamps'
        out[suffix] = (round(ms * hz), detail)
    rank_ms = Fraction(str(exclusive['head_rank_cpu_exclusive_ms']))
    out['head_rank_quant'] = (
        round(rank_ms * hz),
        'post_logits_head CPU-only remainder minus nested argmax/RSP/CPU stamps; guest ' + GUEST_SOURCES['head_rank_quant'])
    return out


def add_sd_token_start(graph):
    """Only in stamp mode, represent the 7.48 ms CPU head step before SD/PI.

    The ordinary G3 graph remains exactly as before when stamps are disabled.
    """
    events = []
    for e in graph.events:
        if e.id == 'token.sd_usb' or e.id.endswith('.token.sd_usb'):
            name = e.id.removesuffix('sd_usb') + 'sd_token_start'
            events.append(Event(name, 'sd_token_start', e.prerequisites, ('cpu',),
                                GUEST_SOURCES['sd_token_start'], 'g3.token.sd_token_start'))
            e = replace(e, prerequisites=(name,))
        events.append(e)
    return replace(graph, events=tuple(events))


def price_console_ops(events, prices):
    """Price only formerly-zero CPU events; never replace sampler or RSP prices."""
    table = console_op_ticks()
    out = dict(prices)
    for event in events:
        parts = event.id.split('.', 2)
        suffix = parts[2] if len(parts) == 3 and parts[1] == 'token' else None
        if suffix in table and event.resources == ('cpu',) and event.id in out and out[event.id].value == 0:
            ticks, basis = table[suffix]
            out[event.id] = Quantity(ticks, 'cp0_tick', 'MEASURED-PHYS', SRC, basis,
                                     'ABBA two trace runs; token 127 only; fixed guest dimensions, kv-independent')
    return out

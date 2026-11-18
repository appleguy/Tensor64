"""Diff the physical token-127 PI timeline against the two-token prefetch replay.

Physical: g3_tick_bound_real_capture.json (CPU-observed PI windows, instrumented
783.7 ms/token run). Both timelines are aligned at the start of ring load 2
(shared phase), which the capture shows in flight at the first layer-0 WQ.
Reports PI busy/idle placement, not exclusive hardware edges.
"""
import argparse
import json
import re
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from .analyze_capture_overlap import capture_intervals
from .token_triage import TICKS_PER_MS

CAPTURE = Path(__file__).with_name('g3_tick_bound_real_capture.json')


def physical_phases(record=None):
    """[(load_id, phase, start_ms, end_ms)] relative to the first window, plus token_ms."""
    record = record or json.loads(CAPTURE.read_text())
    capture = record['instrumented']
    intervals, _ = capture_intervals(capture)
    pi = sorted((x for x in intervals if x[0].startswith('pi_')), key=lambda x: x[1])
    base = pi[0][1]
    rows = [(ident, 'shared' if label == 'pi_shared_window' else 'expert',
             (s - base) / TICKS_PER_MS, (e - base) / TICKS_PER_MS) for label, s, e, ident, _ in pi]
    return rows, capture['ms_per_token']


def idle_gaps(rows):
    out, prev = [], None
    for _, _, start, end in rows:
        if prev is not None and start - prev > 0.5:
            out.append((round(prev, 2), round(start - prev, 2)))
        prev = max(prev or 0, end)
    return out


@lru_cache(maxsize=1)
def _replay_structure(entry_gate, poll_mode, cpu_op_stamps):
    """Reuse validated immutable topology, never per-KV prices or spans."""
    from .spec import Spec
    from .test_compiler import supported
    from .token_sequence import compile_sequence
    graph = compile_sequence(Spec.from_dict(supported()), 2, first_token=False,
                             expanded_g3=True, cross_token_prefetch=True)
    if entry_gate:
        # Console PI window lines: the next token's first ring load issues at token start (+8.0 ms, flat in kv), never
        # ahead of the token boundary. Gate t1's load 2 (loads 0-1 are prefetched before the boundary) on t0's token boundary.
        gate = 't0.token.bookkeeping_and_sync'
        graph = replace(graph, events=tuple(
            replace(e, prerequisites=e.prerequisites + (gate,)) if re.fullmatch(r't1\.load02\.(shared|expert_allowed)', e.id)
            else e for e in graph.events))
    if poll_mode is not None:
        from codesign.event_sim.g3_pi_poll import pi_poll_fences
        graph = pi_poll_fences(graph, input_before_load2=poll_mode in ('input', 'both'),
                               next_pass_poll=poll_mode in ('retire', 'both'))
    base_events = tuple(replace(e, id=e.id.split('.', 1)[1]) for e in graph.events
                        if e.id.startswith('t0.'))
    if cpu_op_stamps:
        # The measured sd_token_start CPU call precedes SD/PI, and has no event in the ordinary recipe.
        # Base service pricing still uses the unstamped events above.
        from .cpu_op_stamp_pricing import add_sd_token_start
        graph = add_sd_token_start(graph)
    return base_events, graph, replace(graph, complete=True, omissions=())


def replay_phases(pi_fifo, softmax_kv, in_situ=False, entry_gate=False, poll_mode=None, observed_pi_busy_ms=None, group_profile=None, cpu_events=False, head_post=False, cpu_op_stamps=False):
    from .service_catalog import price_graph, validate_insitu_softmax_kv
    validate_insitu_softmax_kv(softmax_kv)
    if head_post and cpu_op_stamps:
        raise ValueError('head_post group estimates and console CPU-op stamps are alternate price sources')
    from .inventory import Quantity
    from .replay import replay
    if poll_mode not in (None, 'input', 'retire', 'both'):
        raise ValueError('poll_mode must be input, retire, both or None')
    base_events, graph, schedule_graph = _replay_structure(bool(entry_gate), poll_mode, bool(cpu_op_stamps))
    single = SimpleNamespace(events=base_events, complete=False, omissions=())
    priced = price_graph(single, cache_profile='hot-traced', tile_profile='synthetic-cold',
                         unpack_profile='synthetic-cold', wb_profile='dirty-traced',
                         scaled_group_profile='synthetic-resident', numerics_profile='synthetic-warm',
                         dma_profile='pi_idle_lower', softmax_kv_positions=softmax_kv,
                         group_profile=group_profile).prices
    note = None
    if in_situ:
        from .in_situ_unpriced import price_in_situ
        priced, note = price_in_situ(single, priced)
    zero = Quantity(0, 'cp0_tick', 'DIAGNOSTIC-ASSUMPTION', 'unpriced_zero')
    prices = {e.id: priced.get(e.id.split('.', 1)[1], zero) for e in graph.events if e.service_ref is not None}
    if cpu_events:
        # Opt-in b-nt89 token-127 stamps: rsp_submit/flush and cache writeback priced per ROM layer from observed counts (cpu_event_pricing.py).
        from .cpu_event_pricing import price_events
        prices = price_events(graph.events, prices)
    if head_post:
        # Opt-in head/post CPU events priced from mapped existing group prices (head_post_pricing.py).
        from .head_post_pricing import price_head_post
        prices = price_head_post(graph.events, prices)
    if cpu_op_stamps:
        # Opt-in token-127 per-op console stamps, excluding nested and outside-elapsed work.
        from .cpu_op_stamp_pricing import price_console_ops
        prices = price_console_ops(graph.events, prices)
    if observed_pi_busy_ms is not None:
        # Opt-in observed overlap (codesign.event_sim.observed_overlap): one kv-flat PI occupancy factor from the measured aggregate.
        from codesign.event_sim.observed_overlap import pi_scale
        loads = [i for i in prices if re.fullmatch(r't\d\.load\d+\.(shared|expert)', i)]
        s_ = pi_scale(observed_pi_busy_ms, sum(prices[i].value for i in loads if i.startswith('t0.')) / TICKS_PER_MS)
        prices = {i: replace(q, value=round(q.value * s_)) if i in loads else q for i, q in prices.items()}
    spans = replay(schedule_graph, {}, event_prices=prices, pi_fifo=pi_fifo)
    by = {s.event_id: s for s in spans}
    rows = []
    for k in range(10):
        for phase in ('shared', 'expert'):
            s = by[f't1.load{k:02d}.{phase}']
            rows.append((k, phase, s.start / TICKS_PER_MS, s.end / TICKS_PER_MS))
    end = max(by[i].end for i in ('t0.token.bookkeeping_and_sync', 't1.token.bookkeeping_and_sync'))
    t0 = by['t0.token.bookkeeping_and_sync'].end / TICKS_PER_MS
    return rows, {'t0_end_ms': t0, 'last_t0_pi_end_ms': max(s.end for i, s in by.items()
                  if i.startswith('t0.load') and i.endswith(('shared', 'expert'))) / TICKS_PER_MS,
                  'cadence_ms': (end - by['t0.token.bookkeeping_and_sync'].end) / TICKS_PER_MS, 'in_situ_note': note,
                  'spans': by, 'prices': prices, 'graph': graph}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--softmax-kv', type=float, default=255.0, help='inclusive KV count 128..255; decode index i has i+128 keys')
    parser.add_argument('--in-situ-unpriced', action='store_true')
    parser.add_argument('--cadence-only', action='store_true')
    parser.add_argument('--poll-mode', choices=('input', 'retire', 'both'),
                        help='opt-in firmware pass-poll ring release / token-input PI fence')
    parser.add_argument('--group-profile', choices=('lower', 'upper'),
                        help='opt-in console-probe CPU/cache/SP-DMA group prices (group_pricing.py); default unchanged')
    args = parser.parse_args()
    if args.cadence_only:
        for fifo in (False, True):
            rr, extra = replay_phases(fifo, args.softmax_kv, args.in_situ_unpriced,
                                      poll_mode=args.poll_mode, group_profile=args.group_profile)
            print(json.dumps({'pi_fifo': fifo, 'softmax_kv': args.softmax_kv, 'in_situ': args.in_situ_unpriced,
                              'cadence_ms': extra['cadence_ms'], 'note': extra['in_situ_note']}))
        return
    rows, token_ms = physical_phases()
    load2 = next(r for r in rows if r[0] % 10 == 2 and r[1] == 'shared')
    shifted = [(i, p, s - load2[2], e - load2[2]) for i, p, s, e in rows]
    last_t = max(r[3] for r in shifted if r[0] % 10 == 9)
    print(json.dumps({'source': 'physical token 127', 'ms_per_token': token_ms,
                      'pi_busy_ms': sum(e - s for _, _, s, e in rows),
                      'idle_gaps_after_load2_start': idle_gaps(shifted),
                      'last_load9_pi_end': round(last_t, 2),
                      'next_token_load2_start_if_cadence': round(token_ms, 2),
                      'tail_after_last_pi_ms': round(token_ms - last_t, 2)}))
    for fifo in (False, True):
        rr, extra = replay_phases(fifo, args.softmax_kv, args.in_situ_unpriced,
                                  poll_mode=args.poll_mode)
        l2 = next(r for r in rr if r[0] == 2 and r[1] == 'shared')[2]
        sh = [(i, p, s - l2, e - l2) for i, p, s, e in rr]
        print(json.dumps({'source': 'replay t1', 'pi_fifo': fifo, 'softmax_kv': args.softmax_kv,
                          'idle_gaps_after_load2_start': idle_gaps(sh),
                          'cadence_ms': extra['cadence_ms'],
                          't0_tail_after_last_pi_ms': extra['t0_end_ms'] - extra['last_t0_pi_end_ms']}))


if __name__ == '__main__':
    main()

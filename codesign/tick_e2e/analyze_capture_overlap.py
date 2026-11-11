"""Compare replay service intervals with CPU-observed PI/GEMV capture windows."""
import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path

from .full_expansion import expand_all
from .g3_recipe import compile_g3_reference
from .inventory import Quantity
from .replay import replay
from .service_catalog import price_graph
from .token_triage import TICKS_PER_MS


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end < start:
            raise ValueError('reversed interval')
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def length(intervals):
    return sum(end - start for start, end in union(intervals))


def intersection(left, right):
    a, b = union(left), union(right)
    i = j = total = 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def capture_intervals(capture):
    # Separate shared/expert PI records: each chain uses the same id twice.
    begin_to_end = {65: (67, 'pi_shared_window'), 66: (68, 'pi_expert_window'),
                    120: (121, 'gemv_command_window')}
    reverse = {end: (begin, label) for begin, (end, label) in begin_to_end.items()}
    active, intervals, unmatched = {}, [], Counter()
    first_tick = int(capture['timestamped_events'][0]['tick'])
    for row in capture['timestamped_events']:
        code, ident = int(row['event']), int(row['id'])
        tick = (int(row['tick']) - first_tick) % (1 << 32)
        if code in begin_to_end:
            key = (code, ident)
            if key in active:
                raise ValueError('duplicate capture begin')
            active[key] = (tick, row['detail'])
        elif code in reverse:
            begin, label = reverse[code]
            value = active.pop((begin, ident), None)
            if value is None:
                unmatched[label + '_end'] += 1
            else:
                start, detail = value
                intervals.append((label, start, tick, ident, detail))
    for begin, _ in active:
        unmatched[begin_to_end[begin][1] + '_begin'] += 1
    return intervals, dict(unmatched)


def summary(intervals, pairs):
    by_resource = {}
    for resource, start, end, *_ in intervals:
        by_resource.setdefault(resource, []).append((start, end))
    return {'interval_counts': {k: len(v) for k, v in by_resource.items()},
            'union_ms': {k: length(v) / TICKS_PER_MS for k, v in by_resource.items()},
            'overlap_ms': {a + '&' + b: intersection(by_resource.get(a, []), by_resource.get(b, [])) / TICKS_PER_MS
                           for a, b in pairs}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--intervals', action='store_true', help='also emit every observed and modeled interval')
    parser.add_argument('--dma-profile', choices=('pi_idle_lower', 'pi_stream_lower'), default='pi_idle_lower')
    parser.add_argument('--group-profile', choices=('isolated', 'command_idle'), default='isolated')
    args = parser.parse_args()
    root = Path(__file__).parent
    record = json.loads((root / 'g3_tick_bound_real_capture.json').read_text())
    capture = record['instrumented']
    observed, unmatched = capture_intervals(capture)
    real = [(('pi_window' if label.startswith('pi_') else label), start, end, ident, detail)
            for label, start, end, ident, detail in observed]
    first_wq = next(row for row in real if row[0] == 'gemv_command_window'
                    and capture['matrix_counts'][int(row[4])]['matrix'] == '0'
                    and capture['matrix_counts'][int(row[4])]['layer'] == '0')
    active_pi = [row[3] - record['capture_token_position'] * 10 for row in real
                 if row[0] == 'pi_window' and row[1] <= first_wq[1] < row[2]]
    print(json.dumps({'kind': 'observed_windows', 'unmatched': unmatched,
                      'load_indices_at_first_wq_enqueue': active_pi,
                      **summary(real, [('pi_window', 'gemv_command_window')])}), flush=True)
    graph = expand_all(compile_g3_reference(), overlap=True)
    profiles = dict(cache_profile='hot-traced', tile_profile='synthetic-cold',
                    unpack_profile='synthetic-cold', wb_profile='dirty-traced',
                    scaled_group_profile='synthetic-resident', numerics_profile='synthetic-warm',
                    dma_profile=args.dma_profile)
    pricing = price_graph(graph, **profiles)
    slope = json.loads((root / 'g3_rsp_pi_chain_calibration.json').read_text())['mean_slope_ticks_per_group']['idle']
    prices = dict(pricing.prices)
    if args.group_profile == 'command_idle':
        for e in graph.events:
            if e.operation == 'rsp_scaled_i4_group' and e.id in prices:
                prices[e.id] = Quantity(math.ceil(slope), 'cp0_tick', 'SENSITIVITY', 'g3_rsp_pi_chain_calibration.json')
    zero = Quantity(0, 'cp0_tick', 'DIAGNOSTIC-ASSUMPTION', 'unpriced_zero')
    diag = {e.id: prices.get(e.id, zero) for e in graph.events if e.service_ref is not None}
    spans = replay(replace(graph, complete=True, omissions=()), {}, event_prices=diag)
    events = {e.id: e for e in graph.events}
    modeled = [(resource, s.start, s.end, s.event_id, events[s.event_id].operation)
               for s in spans if s.end > s.start for resource in s.resources]
    data = summary(modeled, [('pi', 'rsp'), ('pi', 'cpu'), ('rsp', 'sp_dma')])
    wq_start = next(s.start for s in spans if s.event_id == 'p00.q.sp.chunk0.compute0')
    data['pi_loads_at_first_wq_compute'] = [row[3] for row in modeled
                                              if row[0] == 'pi' and row[1] <= wq_start < row[2]]
    data.update(kind='modeled_service', profile=args.dma_profile, group_profile=args.group_profile,
                replay_ms=max(s.end for s in spans) / TICKS_PER_MS,
                priced_events=len(prices), unpriced_events=len(pricing.unpriced))
    print(json.dumps(data), flush=True)
    if args.intervals:
        for kind, rows in [('observed_window', real), ('modeled_service', modeled)]:
            for resource, start, end, ident, detail in rows:
                print(json.dumps({'kind': kind, 'resource': resource, 'start_tick': start,
                                  'end_tick': end, 'id': ident, 'detail': detail}))


if __name__ == '__main__':
    main()

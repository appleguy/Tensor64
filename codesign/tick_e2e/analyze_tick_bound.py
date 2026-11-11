"""Compare conditional replay sensitivities against physical G3 calibrations."""
import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import replace
from pathlib import Path

from .full_expansion import expand_all
from .g3_recipe import compile_g3_reference
from .inventory import Quantity
from .replay import replay
from .service_catalog import price_graph
from .token_triage import TICKS_PER_MS


def dependency_critical_path(graph, prices):
    """Longest dependency path, relaxing resource contention and unpriced work."""
    if any(e.kind == 'isr' or e.alt_group is not None for e in graph.events):
        raise ValueError('critical path requires a graph without ISR or alternatives')
    children = defaultdict(list)
    pending = {}
    end = {}
    for event in graph.events:
        pending[event.id] = len(event.prerequisites)
        for parent in event.prerequisites:
            children[parent].append(event.id)
    ready = deque(k for k, n in pending.items() if not n)
    by_id = {event.id: event for event in graph.events}
    while ready:
        key = ready.popleft()
        event = by_id[key]
        duration = prices[key].value if key in prices else 0
        end[key] = max((end[p] for p in event.prerequisites), default=0) + duration
        for child in children[key]:
            pending[child] -= 1
            if pending[child] == 0:
                ready.append(child)
    if len(end) != len(graph.events):
        raise ValueError('dependency cycle or missing prerequisite')
    return max(end.values(), default=0)


def main():
    root = Path(__file__).parent
    graph = expand_all(compile_g3_reference(), overlap=True)
    profiles = dict(cache_profile='hot-traced', tile_profile='synthetic-cold',
                    unpack_profile='synthetic-cold', wb_profile='dirty-traced',
                    scaled_group_profile='synthetic-resident')
    pricing = price_graph(graph, **profiles)
    bounds = json.loads((root / 'conservative_bounds.json').read_text())
    calibration = json.loads((root / 'g3_rsp_pi_chain_calibration.json').read_text())
    capture = json.loads((root / 'g3_tick_bound_real_capture.json').read_text())
    slopes = calibration['mean_slope_ticks_per_group']
    group_ids = {e.id for e in graph.events if e.operation == 'rsp_scaled_i4_group'}
    family_names = {'q': 'wq', 'k': 'wk', 'v': 'wv', 'o': 'wo',
                    'eg': 'expert_gate', 'eu': 'expert_up', 'ed': 'expert_down',
                    'engram_projection': 'engram'}
    counts = Counter(family_names.get(k.split('.')[1], k.split('.')[1]) for k in group_ids)
    if (len(group_ids) != capture['instrumented']['total_groups']
            or dict(counts) != capture['instrumented']['groups_by_matrix']
            or not group_ids <= pricing.prices.keys()):
        raise ValueError('scaled-group count or pricing differs from capture')
    print('captured groups', capture['instrumented']['total_groups'], 'matrix records',
          len(capture['instrumented']['matrix_counts']), flush=True)
    for name, ticks in [('isolated', None), ('command_idle', math.ceil(slopes['idle'])),
                        ('command_stream', math.ceil(slopes['stream']))]:
        prices = dict(pricing.prices)
        if ticks is not None:
            for key in group_ids:
                prices[key] = Quantity(ticks, 'cp0_tick', 'SENSITIVITY',
                                       'g3_rsp_pi_chain_calibration.json')
        resources = defaultdict(int)
        groups = defaultdict(lambda: [0, 0])
        unpriced = defaultdict(int)
        serial = 0
        for event in graph.events:
            if event.service_ref is None:
                continue
            price = prices.get(event.id)
            if price is None:
                unpriced[event.operation] += 1
                serial += bounds[event.operation]['ticks']
                continue
            serial += price.value
            for resource in event.resources:
                resources[resource] += price.value
            if event.id in group_ids:
                family = event.id.split('.')[1]
                groups[family][0] += 1
                groups[family][1] += price.value
        critical = dependency_critical_path(graph, prices)
        resource_max = max(resources.values(), default=0)
        zero = Quantity(0, 'cp0_tick', 'DIAGNOSTIC-ASSUMPTION', 'unpriced_zero')
        diagnostic_prices = {e.id: prices.get(e.id, zero) for e in graph.events
                             if e.service_ref is not None}
        spans = replay(replace(graph, complete=True, omissions=()), {}, event_prices=diagnostic_prices)
        elapsed = max((span.end for span in spans), default=0)
        ms = lambda n: round(n / TICKS_PER_MS, 6)
        print(json.dumps({'scenario': name, 'group_ticks': ticks or next(prices[k].value for k in group_ids),
                          'groups': {k: {'count': n, 'service_ms': ms(t)} for k, (n, t) in sorted(groups.items())},
                          'resources_ms': {k: ms(v) for k, v in sorted(resources.items())},
                          'dependency_critical_path_ms': ms(critical),
                          'relaxed_max_ms': ms(max(critical, resource_max)),
                          'priced_only_replay_ms': ms(elapsed), 'conditional_serial_ms': ms(serial),
                          'priced_events': len(prices), 'unpriced_events': sum(unpriced.values()),
                          'unpriced_by_operation': dict(sorted(unpriced.items()))}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()

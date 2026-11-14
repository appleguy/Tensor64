#!/usr/bin/env python3
"""Derive a hypothetical group lease ledger from host selection traces.

No event here is an executed DMA, an implemented layer-major schedule, or a
priced Tick service. Routes must already have been obtained by serial replay.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

# Pinned G3 chain geometry used by codesign/binding_chain_750/lever9/price_schedule.py.
SHARED = 883328
EXPERT = 495360
LAYERS = 10
GROUP_LAYERS = 2
HISTORICAL_RING = 3 * (SHARED + EXPERT)


def parse_log(path):
    cases = {}
    for line in Path(path).read_text().splitlines():
        if not line.startswith(('lease_case ', 'lease_routes ')):
            continue
        kind, *fields = line.split()
        values = dict(field.split('=', 1) for field in fields)
        name = values.pop('case')
        if kind == 'lease_case':
            if name in cases:
                raise ValueError('duplicate case')
            cases[name] = {'metadata': {k: int(v) for k, v in values.items()}, 'traces': {}}
        else:
            if name not in cases:
                raise ValueError('routes before case')
            slot = int(values['slot'])
            if slot in cases[name]['traces']:
                raise ValueError('duplicate slot')
            cases[name]['traces'][slot] = [tuple(map(int, item.split(':'))) for item in values['selects'].split(',')]
    if not cases:
        raise ValueError('no lease cases')
    return cases


def model_case(case):
    meta, traces = case['metadata'], case['traces']
    a1, a2, second = (meta[key] for key in ('accepted1', 'accepted2', 'evaluated_second'))
    if any(x not in (0, 1) for x in (a1, a2, second, meta['stopped'])) or (a2 and not (a1 and second)):
        raise ValueError('invalid outcome')
    if set(traces) != ({0, 1} if second else {0}):
        raise ValueError('missing or extra candidate trace')
    if meta['snapshot_bytes'] <= 0 or meta['snapshot_count'] <= 0:
        raise ValueError('invalid host snapshot accounting')
    # Each candidate must select exactly the same valid expert twice per layer.
    # Otherwise this particular one-fetch-per-union ledger is not justified.
    for trace in traces.values():
        if len(trace) != 2 * LAYERS or any(not 0 <= layer < LAYERS or not 0 <= expert < 10 for layer, expert in trace):
            raise ValueError('invalid selection trace')
        for layer in range(LAYERS):
            selected = [expert for physical, expert in trace if physical == layer]
            if len(selected) != 2 or selected[0] != selected[1]:
                raise ValueError('layer expert differs across visits')
    snapshots = meta['snapshot_bytes'] * meta['snapshot_count']
    groups, chain, peak = [], 0, 0
    for group in range(LAYERS // GROUP_LAYERS):
        layers = range(group * GROUP_LAYERS, (group + 1) * GROUP_LAYERS)
        union = {layer: sorted({expert for trace in traces.values() for physical, expert in trace if physical == layer}) for layer in layers}
        events = []
        for layer in layers:
            events.append({'op': 'acquire', 'region': f'shared.l{layer}', 'bytes': SHARED})
            for expert in union[layer]:
                events.append({'op': 'acquire', 'region': f'expert.l{layer}.e{expert}', 'bytes': EXPERT})
        # Whole group stays live until every candidate's second visit completes.
        for slot, trace in sorted(traces.items()):
            seen = Counter()
            for layer, expert in trace:
                if layer in layers:
                    visit = seen[layer]; seen[layer] += 1
                    events.append({'op': 'read', 'candidate': slot, 'visit': visit, 'layer': layer,
                                   'regions': [f'shared.l{layer}', f'expert.l{layer}.e{expert}']})
        for event in list(events):
            if event['op'] == 'acquire':
                events.append({'op': 'release', 'region': event['region']})
        # Sweep all declared leases; snapshot storage is conservatively held
        # throughout. Other allocations are explicitly outside this ledger.
        active = {}; live = measured_peak = 0
        for event in events:
            op = event['op']
            if op == 'acquire':
                active[event['region']] = event['bytes']; live += event['bytes']
            elif op == 'release':
                live -= active.pop(event['region'])
            elif not all(region in active for region in event['regions']):
                raise ValueError('reader outside modeled lease')
            event['live_group_payload_bytes'] = live
            event['live_declared_components_bytes'] = snapshots + live
            measured_peak = max(measured_peak, live)
        group_bytes = GROUP_LAYERS * SHARED + EXPERT * sum(map(len, union.values()))
        if active or live or measured_peak != group_bytes:
            raise ValueError('invalid lease lifetime accounting')
        chain += group_bytes
        peak = max(peak, group_bytes)
        groups.append({'group': group, 'experts_by_layer': {str(k): v for k, v in union.items()},
                       'payload_bytes': group_bytes, 'events': events})
    return {'outcome': meta, 'candidate_count': len(traces),
            'wrong_first_candidate_evaluated_and_discarded': bool(second and not a1),
            'chain_payload_bytes_assuming_one_fetch_per_union': chain,
            'maximum_group_payload_bytes': peak, 'historical_three_slot_payload_bytes': HISTORICAL_RING,
            'group_payload_slack_only': HISTORICAL_RING - peak,
            'host_snapshots_bytes': snapshots, 'declared_components_peak_bytes': snapshots + peak,
            'groups': groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    args = parser.parse_args()
    cases = parse_log(args.log)
    result = {'schema': 'host-route-union-lease-model-v1', 'certified': False,
              'limits': ['serial host selection traces; modeled leases, not observed loads',
                         'pre-known routes and group-by-group traversal are hypothetical, causality not proven',
                         'one group at a time; no prefetch; no timing or Tick pricing',
                         'declared peak includes only modeled group payload and six host snapshots; total is unknown',
                         'alignment, model, backend, activations, DMA/PI and other allocations omitted'],
              'cases': {name: model_case(case) for name, case in cases.items()}}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()

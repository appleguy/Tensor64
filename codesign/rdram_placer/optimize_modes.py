#!/usr/bin/env python3
"""Exactly compare explicitly supplied PI ring modes, not inferred modes.

Each mode supplies a complete optimize.py event/stage specification.  Modes
must represent the same allocation and event workload; only stage geometry,
slot selection, PI request counts and PI chunk sizes may differ. All timing,
consumer, lookahead, resource and phase assumptions remain caller-provided.
"""
import argparse
import copy
import json
from pathlib import Path

from optimize import solve, InfeasiblePlacement


def workload(spec):
    """Canonicalize exactly the fields allowed to vary across ring modes."""
    spec = copy.deepcopy(spec)
    if not spec.get('events') or not spec.get('stages') or 'stage_holds' not in spec:
        raise ValueError('every mode needs an event schedule and explicit stage holds')
    stages = spec['stages']
    stage_objects = {s['object'] for s in stages}
    if len(stage_objects) != len(stages):
        raise ValueError('stage objects must be distinct')
    for stage in stages:
        for key in ('slot_count', 'slot_stride_bytes', 'slot_bytes'):
            stage.pop(key)
    for obj in spec['objects']:
        if obj['id'] in stage_objects:
            obj.pop('size_bytes')
        obj.pop('requests_per_token')
    for event in spec['events']:
        if event.get('resource') == 'pi':
            event.pop('requests')
            event.pop('chunk_bytes')
    for hold in spec['stage_holds']:
        hold.pop('slot')
    return spec


def peak(spec, result):
    placement = {p['id']: p for p in result['placements']}
    return max(sum(o['size_bytes'] for o in spec['objects']
                   if placement[o['id']]['tier'] == 'rdram' and phase in o['live_phases'])
               for phase in spec['phases'])


def optimize_modes(document):
    modes = document['modes']
    if not isinstance(modes, list) or not modes:
        raise ValueError('at least one explicit mode required')
    names = [m['id'] for m in modes]
    if any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
        raise ValueError('mode IDs must be nonempty and unique')
    reference = workload(modes[0]['spec'])
    for mode in modes[1:]:
        if workload(mode['spec']) != reference:
            raise ValueError(mode['id'] + ': modes must describe the same workload')
    results = []
    for mode in modes:
        try:
            result = solve(mode['spec'])
        except InfeasiblePlacement:
            results.append({'id': mode['id'], 'status': 'INFEASIBLE'})
            continue
        moved = sum(row['bytes'] for row in result['pi_serial_schedule'])
        offsets = sum(p['offset_bytes'] for p in result['placements'])
        results.append({'id': mode['id'], 'status': 'OPTIMAL_EXPERIMENTAL',
                        'peak_rdram_bytes': peak(mode['spec'], result),
                        'streamed_bytes': moved, 'sum_offsets': offsets, 'result': result})
    feasible = [r for r in results if r['status'] == 'OPTIMAL_EXPERIMENTAL']
    if not feasible:
        raise InfeasiblePlacement('all declared modes infeasible')
    best = min(feasible, key=lambda r: (r['result']['critical_path_ticks'],
                                        r['streamed_bytes'], r['sum_offsets'], r['id']))
    answer = {'selected_mode': best['id'], 'modes': results,
              'warning': 'EXPERIMENTAL exact comparison only among supplied modes and supplied event/lifetime assumptions; not deployable'}
    baseline_id = document.get('baseline_mode')
    if baseline_id is not None:
        matches = [r for r in results if r['id'] == baseline_id]
        if not matches or matches[0]['status'] != 'OPTIMAL_EXPERIMENTAL':
            raise ValueError('baseline mode missing or infeasible')
        answer['baseline_peak_rdram_bytes'] = matches[0]['peak_rdram_bytes']
        answer['selected_peak_rdram_delta_bytes'] = best['peak_rdram_bytes'] - matches[0]['peak_rdram_bytes']
    return answer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('modes', type=Path)
    args = p.parse_args()
    print(json.dumps(optimize_modes(json.loads(args.modes.read_text())), indent=2))

if __name__ == '__main__': main()

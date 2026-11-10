#!/usr/bin/env python3
"""Experimental static-residency MILP. Output is NOT a deployable layout."""
import argparse
import json
import math
from pathlib import Path

import highspy

COUNT_HZ = 46_875_000
SETUP_TICKS = 57.967
BYTE_TICKS = 2.407765
POLICY = 7_597_480
PHYSICAL = 8_388_608
TIERS = ('rdram', 'cart_rom')


def solve(spec):
    """Minimize serialized PI service for explicitly specified static candidates.

    Fixed assignments and phase sets are input facts, not inferred from a heap
    sample. Addresses are tier-relative; no runtime relocation is implied.
    """
    objects = spec['objects']
    phases = set(spec['phases'])
    if not objects or not phases or len({o['id'] for o in objects}) != len(objects):
        raise ValueError('nonempty unique objects and phases required')
    capacities = spec['capacities']
    if set(capacities) != set(TIERS) or not 0 < capacities['rdram'] <= POLICY or not 0 < capacities['cart_rom'] <= 67108864:
        raise ValueError('invalid tier capacities or strict RDRAM policy')
    for o in objects:
        for key in ('size_bytes', 'alignment_bytes', 'bytes_per_token', 'requests_per_token'):
            if isinstance(o[key], bool) or not isinstance(o[key], int) or o[key] < (1 if key in ('size_bytes', 'alignment_bytes') else 0):
                raise ValueError(f"{o['id']}: invalid {key}")
        if not set(o['live_phases']) or not set(o['live_phases']) <= phases:
            raise ValueError(f"{o['id']}: invalid phases")
        if o.get('fixed_tier') not in (None, *TIERS):
            raise ValueError(f"{o['id']}: invalid fixed tier")
        if 'fixed_offset' in o and (o.get('fixed_tier') not in TIERS or not isinstance(o['fixed_offset'], int) or o['fixed_offset'] < 0 or o['fixed_offset'] % o['alignment_bytes']):
            raise ValueError(f"{o['id']}: fixed offset requires aligned fixed tier")
        if o.get('pinned') and o.get('fixed_tier', 'rdram') != 'rdram':
            raise ValueError(f"{o['id']}: pinned object must reside in RDRAM")
        if o.get('access_evidence') not in ('MEASURED', 'STATIC', 'ESTIMATED'):
            raise ValueError(f"{o['id']}: missing access evidence")
        # Cartridge storage is persistent: only phase-exclusive RDRAM aliases.
    h = highspy.Highs()
    h.setOptionValue('output_flag', False)
    h.setOptionValue('threads', 1)
    h.setOptionValue('random_seed', 0)
    x, address = {}, {}
    integer = highspy.HighsVarType.kInteger
    for i, o in enumerate(objects):
        for tier in TIERS:
            x[i, tier] = h.addBinary(name=f'x_{i}_{tier}')
            q = h.addVariable(lb=0, ub=capacities[tier] // o['alignment_bytes'], type=integer, name=f'q_{i}_{tier}')
            address[i, tier] = q * o['alignment_bytes']
            h.addConstr(address[i, tier] + o['size_bytes'] * x[i, tier] <= capacities[tier] * x[i, tier])
        h.addConstr(sum(x[i, tier] for tier in TIERS) == 1)
        if o.get('pinned'):
            h.addConstr(x[i, 'rdram'] == 1)
        if 'fixed_tier' in o:
            h.addConstr(x[i, o['fixed_tier']] == 1)
        if 'fixed_offset' in o:
            h.addConstr(address[i, o['fixed_tier']] == o['fixed_offset'])
    for i, a in enumerate(objects):
        for j in range(i + 1, len(objects)):
            b = objects[j]
            for tier in TIERS:
                if tier == 'rdram' and not set(a['live_phases']) & set(b['live_phases']):
                    continue
                order = h.addBinary(name=f'order_{i}_{j}_{tier}')
                M = capacities[tier] + max(a['size_bytes'], b['size_bytes'])
                h.addConstr(address[i,tier] + a['size_bytes'] <= address[j,tier] + M*(3-x[i,tier]-x[j,tier]-order))
                h.addConstr(address[j,tier] + b['size_bytes'] <= address[i,tier] + M*(2-x[i,tier]-x[j,tier]+order))
    # Tick objective is serial PI occupancy only, not event critical-path latency.
    costs = [o['requests_per_token'] * SETUP_TICKS + o['bytes_per_token'] * BYTE_TICKS for o in objects]
    objective = sum(costs[i] * x[i,'cart_rom'] for i in range(len(objects)))
    h.minimize(objective)
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise ValueError('placement infeasible or solver did not prove optimality: ' + str(h.getModelStatus()))
    best = h.val(objective)
    # Keep the PI optimum, then prefer fewer transferred bytes, then compact offsets.
    h.addConstr(objective <= best + 1e-5)
    streamed = sum(o['bytes_per_token'] * x[i,'cart_rom'] for i,o in enumerate(objects))
    h.minimize(streamed)
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise ValueError('secondary objective not optimal')
    h.addConstr(streamed <= round(h.val(streamed)))
    h.minimize(sum(address[i,t] for i in range(len(objects)) for t in TIERS))
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise ValueError('packing objective not optimal')
    result = []
    for i, o in enumerate(objects):
        tier = next(t for t in TIERS if h.val(x[i,t]) > .5)
        result.append({'id': o['id'], 'tier': tier, 'offset_bytes': round(h.val(address[i,tier])),
                       'size_bytes': o['size_bytes'], 'live_phases': o['live_phases'],
                       'access_evidence': o['access_evidence']})
    serial = [{'id': o['id'], 'bytes': o['bytes_per_token'], 'requests': o['requests_per_token'],
               'ticks': costs[i]} for i, o in enumerate(objects) if result[i]['tier'] == 'cart_rom']
    total_ticks = sum(row['ticks'] for row in serial)
    return {'status': 'OPTIMAL_EXPERIMENTAL', 'placements': result, 'pi_serial_schedule': serial,
            'pi_ticks_per_token': total_ticks, 'pi_ms_per_token': total_ticks * 1000 / COUNT_HZ,
            'warning': 'EXTRAPOLATED serial PI service only; not whole-token critical path or deployable layout'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('spec', type=Path)
    args = p.parse_args()
    print(json.dumps(solve(json.loads(args.spec.read_text())), indent=2))

if __name__ == '__main__': main()

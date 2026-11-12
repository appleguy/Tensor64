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


class InfeasiblePlacement(ValueError):
    """The solver proved that the given placement constraints are infeasible."""


def solve(spec):
    """Minimize a supplied event DAG's makespan, or serialized PI service.

    Fixed assignments and phase sets are input facts, not inferred from a heap
    sample. Addresses are tier-relative; no runtime relocation is implied.
    Optional excluded_ranges are v2-style named, tier-relative address windows
    that no object (including a phase-exclusive alias) may occupy.
    """
    objects = spec['objects']
    phase_order = spec['phases']
    if not isinstance(phase_order, list) or any(not isinstance(p, str) or not p for p in phase_order):
        raise ValueError('phases must be a list of nonempty strings')
    phases = set(phase_order)
    if (not objects or not phases or len(phases) != len(phase_order) or
        len({o['id'] for o in objects}) != len(objects)):
        raise ValueError('nonempty unique objects and phases required')
    capacities = spec['capacities']
    policy = spec.get('rdram_policy_bytes', POLICY)
    max_policy = PHYSICAL if 'rdram_policy_bytes' in spec else POLICY
    if (set(capacities) != set(TIERS) or
        any(isinstance(v, bool) or not isinstance(v, int) for v in capacities.values()) or
        isinstance(policy, bool) or not isinstance(policy, int) or not 0 < policy <= max_policy or
        not 0 < capacities['rdram'] <= max_policy or
        not 0 < capacities['cart_rom'] <= 67108864):
        raise ValueError('invalid physical capacities or strict RDRAM policy')
    excluded = spec.get('excluded_ranges', [])
    if not isinstance(excluded, list):
        raise ValueError('excluded_ranges must be a list')
    for r in excluded:
        if (not isinstance(r, dict) or r.get('tier') not in TIERS or
            not isinstance(r.get('id'), str) or not r['id'] or
            any(isinstance(r.get(k), bool) or not isinstance(r.get(k), int)
                for k in ('offset_bytes', 'size_bytes')) or
            r['offset_bytes'] < 0 or r['size_bytes'] <= 0 or
            r['offset_bytes'] + r['size_bytes'] > capacities[r['tier']]):
            raise ValueError('invalid excluded range')
    def fixed_offset(obj):
        value = obj['fixed_offset']
        if obj.get('fixed_tier') == 'rdram' and 0x80000000 <= value < 0xc0000000:
            return value & 0x1fffffff
        return value
    for o in objects:
        for key in ('size_bytes', 'alignment_bytes', 'bytes_per_token', 'requests_per_token'):
            if isinstance(o[key], bool) or not isinstance(o[key], int) or o[key] < (1 if key in ('size_bytes', 'alignment_bytes') else 0):
                raise ValueError(f"{o['id']}: invalid {key}")
        if not set(o['live_phases']) or not set(o['live_phases']) <= phases:
            raise ValueError(f"{o['id']}: invalid phases")
        if o.get('fixed_tier') not in (None, *TIERS):
            raise ValueError(f"{o['id']}: invalid fixed tier")
        if 'fixed_offset' in o and (o.get('fixed_tier') not in TIERS or isinstance(o['fixed_offset'], bool) or not isinstance(o['fixed_offset'], int) or o['fixed_offset'] < 0 or fixed_offset(o) % o['alignment_bytes']):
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
            h.addConstr(address[i, o['fixed_tier']] == fixed_offset(o))
        for j, r in enumerate(excluded):
            tier = r['tier']
            before = h.addBinary(name=f'before_excluded_{i}_{j}')
            # Selected objects must lie entirely before OR after the window.
            # For unselected tiers the existing address==0 constraint makes
            # both branches inactive. The window is never lifetime-reusable.
            M = capacities[tier] + o['size_bytes']
            h.addConstr(address[i, tier] + o['size_bytes'] <=
                        r['offset_bytes'] + M * (2 - x[i, tier] - before))
            h.addConstr(address[i, tier] >= r['offset_bytes'] + r['size_bytes'] -
                        M * (1 - x[i, tier] + before))
    for phase in phase_order:
        active = [i for i, o in enumerate(objects) if phase in o['live_phases']]
        if active:
            h.addConstr(sum(objects[i]['size_bytes'] * x[i, 'rdram'] for i in active) <= policy)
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
    costs = [o['requests_per_token'] * SETUP_TICKS + o['bytes_per_token'] * BYTE_TICKS for o in objects]
    events = spec.get('events')
    if events is None and ('stages' in spec or 'stage_holds' in spec):
        raise ValueError('stage constraints require an event schedule')
    if events is not None:
        if not isinstance(events, list) or not events:
            raise ValueError('events must be a nonempty topologically ordered list')
        indices = {o['id']: i for i, o in enumerate(objects)}
        stages = spec.get('stages')
        holds = spec.get('stage_holds')
        stage_dependencies = {}
        if stages is not None or holds is not None:
            if not isinstance(stages, list) or not stages or not isinstance(holds, list):
                raise ValueError('stage validation requires nonempty stages and stage_holds')
            stage_map = {}
            stage_objects = set()
            for stage in stages:
                sid, oid = stage['id'], stage['object']
                if not isinstance(sid, str) or not sid or sid in stage_map or oid not in indices:
                    raise ValueError('invalid stage ID or storage object')
                if oid in stage_objects:
                    raise ValueError('stage storage object cannot back multiple rings')
                stage_objects.add(oid)
                obj = objects[indices[oid]]
                count, stride, slot = stage['slot_count'], stage['slot_stride_bytes'], stage['slot_bytes']
                if (any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (count, stride, slot)) or
                    not obj.get('pinned') or obj['alignment_bytes'] % 64 or stride % 64 or slot % 8 or slot > stride or
                    (count - 1) * stride + slot > obj['size_bytes']):
                    raise ValueError(sid + ': invalid pinned, aligned stage geometry')
                stage_map[sid] = stage
            event_positions = {e['id']: i for i, e in enumerate(events)}
            if len(event_positions) != len(events):
                raise ValueError('duplicate event ID')
            acquisitions, slot_releases = set(), {}
            for hold in holds:
                sid, slot = hold['stage'], hold['slot']
                acquire, release = hold['acquire'], hold['release']
                if (sid not in stage_map or isinstance(slot, bool) or not isinstance(slot, int) or
                    not 0 <= slot < stage_map[sid]['slot_count'] or acquire not in event_positions or
                    release not in event_positions or event_positions[release] < event_positions[acquire] or
                    acquire in acquisitions):
                    raise ValueError('invalid or duplicate stage hold')
                acquisition = events[event_positions[acquire]]
                chunk = acquisition.get('chunk_bytes')
                if (acquisition.get('resource') != 'pi' or 'pi_object' not in acquisition or
                    isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1 or chunk % 8 or
                    chunk > stage_map[sid]['slot_bytes'] or
                    acquisition.get('bytes', 0) > chunk * acquisition.get('requests', 0)):
                    raise ValueError(acquire + ': transfer does not fit its stage slot')
                storage = objects[indices[stage_map[sid]['object']]]
                covered = {e['phase'] for e in events[event_positions[acquire]:event_positions[release] + 1]}
                if not covered <= set(storage['live_phases']):
                    raise ValueError(sid + ': stage lifetime excludes an in-flight phase')
                previous = slot_releases.get((sid, slot))
                if previous is not None:
                    if event_positions[previous] >= event_positions[acquire]:
                        raise ValueError(sid + ': slot reuse precedes previous release')
                    stage_dependencies.setdefault(acquire, set()).add(previous)
                if acquire != release:
                    stage_dependencies.setdefault(release, set()).add(acquire)
                slot_releases[sid, slot] = release
                acquisitions.add(acquire)
            if acquisitions != {e['id'] for e in events if e.get('resource') == 'pi'}:
                raise ValueError('each PI event needs exactly one stage hold')
        elif 'stage_holds' in spec or 'stages' in spec:
            raise ValueError('both stages and stage_holds are required')
        counts = {o['id']: [0, 0] for o in objects}
        ends, resource_end = {}, {}
        makespan = h.addVariable(lb=0, name='makespan')
        phase_indices = {phase: i for i, phase in enumerate(phase_order)}
        last_phase_index = -1
        phase_end = previous_phase_end = None
        for event in events:
            eid, resource = event['id'], event['resource']
            if not isinstance(eid, str) or not eid or eid in ends or not isinstance(resource, str) or not resource:
                raise ValueError('invalid or duplicate event ID/resource')
            explicit = event.get('after', [])
            if not isinstance(explicit, list) or any(not isinstance(dep, str) for dep in explicit):
                raise ValueError(eid + ': after must be a list of event IDs')
            dependencies = list(explicit) + sorted(stage_dependencies.get(eid, set()) - set(explicit))
            if not isinstance(dependencies, list) or len(dependencies) != len(set(dependencies)) or any(dep not in ends for dep in dependencies):
                raise ValueError(eid + ': dependencies must be distinct earlier events')
            fixed = event['duration_ticks']
            if isinstance(fixed, bool) or not isinstance(fixed, int) or fixed < 0:
                raise ValueError(eid + ': duration_ticks must be a nonnegative integer')
            if event['phase'] not in phases:
                raise ValueError(eid + ': unknown phase')
            phase_index = phase_indices[event['phase']]
            if phase_index < last_phase_index:
                raise ValueError(eid + ': event phases must follow declared order')
            if phase_index != last_phase_index:
                previous_phase_end = phase_end
                phase_end = h.addVariable(lb=0, name='phase_end_' + str(phase_index))
                last_phase_index = phase_index
            uses = event.get('uses', [])
            if (not isinstance(uses, list) or any(not isinstance(oid, str) for oid in uses) or
                len(uses) != len(set(uses)) or any(oid not in indices for oid in uses) or
                any(event['phase'] not in objects[indices[oid]]['live_phases'] for oid in uses)):
                raise ValueError(eid + ': invalid object use or lifetime')
            start = h.addVariable(lb=0, name='event_start_' + eid)
            duration = fixed
            if 'pi_object' in event:
                oid = event['pi_object']
                if oid not in indices or resource != 'pi' or event['phase'] not in objects[indices[oid]]['live_phases']:
                    raise ValueError(eid + ': invalid PI object, resource or lifetime')
                b, n = event['bytes'], event['requests']
                if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (b, n)):
                    raise ValueError(eid + ': PI bytes and requests must be positive integers')
                counts[oid][0] += b
                counts[oid][1] += n
                duration += (n * SETUP_TICKS + b * BYTE_TICKS) * x[indices[oid], 'cart_rom']
            elif resource == 'pi':
                raise ValueError(eid + ': PI event requires a pi_object')
            for dep in dependencies:
                h.addConstr(start >= ends[dep])
            if resource in resource_end:
                h.addConstr(start >= resource_end[resource])
            # A phase denotes an exclusive lifetime epoch, not merely a label.
            # Explicit barriers make disjoint-phase address overlays safe even
            # when different resources would otherwise execute concurrently.
            if previous_phase_end is not None:
                h.addConstr(start >= previous_phase_end)
            ends[eid] = start + duration
            resource_end[resource] = ends[eid]
            h.addConstr(phase_end >= ends[eid])
            h.addConstr(makespan >= ends[eid])
        for obj in objects:
            if counts[obj['id']] != [obj['bytes_per_token'], obj['requests_per_token']]:
                raise ValueError(obj['id'] + ': scheduled PI totals differ from input')
        objective = makespan
    else:
        objective = sum(costs[i] * x[i,'cart_rom'] for i in range(len(objects)))
    h.minimize(objective)
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        if h.getModelStatus() == highspy.HighsModelStatus.kInfeasible:
            raise InfeasiblePlacement('placement is infeasible')
        raise ValueError('placement infeasible or solver did not prove optimality: ' + str(h.getModelStatus()))
    best = h.val(objective)
    # Keep the primary optimum, then prefer fewer transferred bytes and compact offsets.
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
    output = {'status': 'OPTIMAL_EXPERIMENTAL', 'placements': result, 'pi_serial_schedule': serial,
            'pi_ticks_per_token': total_ticks, 'pi_ms_per_token': total_ticks * 1000 / COUNT_HZ,
            'warning': 'EXTRAPOLATED serial PI service only; not whole-token critical path or deployable layout'}
    if events is not None:
        # Reconstruct the earliest schedule for the selected placement; unlike
        # solver slack variables it has a deterministic, directly auditable start.
        placement = {r['id']: r['tier'] for r in result}
        finished, resource_finished, schedule, pi_schedule = {}, {}, [], []
        current_phase = None
        phase_floor, current_phase_end = 0, 0
        for event in events:
            if event['phase'] != current_phase:
                phase_floor = current_phase_end
                current_phase = event['phase']
            dependencies = list(event.get('after', [])) + sorted(stage_dependencies.get(event['id'], set()) - set(event.get('after', [])))
            start = max([phase_floor, resource_finished.get(event['resource'], 0)] +
                        [finished[dep] for dep in dependencies])
            duration = event['duration_ticks']
            transferred = 'pi_object' in event and placement[event['pi_object']] == 'cart_rom'
            service = (event['requests'] * SETUP_TICKS + event['bytes'] * BYTE_TICKS) if transferred else 0
            duration += service
            end = start + duration
            current_phase_end = max(current_phase_end, end)
            finished[event['id']] = resource_finished[event['resource']] = end
            schedule.append({'id': event['id'], 'resource': event['resource'], 'phase': event['phase'],
                             'start_ticks': start, 'end_ticks': end})
            if event['resource'] == 'pi':
                pi_schedule.append({'id': event['id'], 'object': event['pi_object'],
                                    'phase': event['phase'], 'start_ticks': start, 'end_ticks': end,
                                    'source_tier': placement[event['pi_object']],
                                    'bytes': event['bytes'] if transferred else 0,
                                    'requests': event['requests'] if transferred else 0,
                                    'ticks': service, 'fixed_ticks': event['duration_ticks']})
        total = max(finished.values())
        output.update(event_schedule=schedule, pi_serial_schedule=pi_schedule, critical_path_ticks=total,
                      critical_path_ms=total * 1000 / COUNT_HZ,
                      warning='EXTRAPOLATED supplied ordered DAG with conservative phase barriers; not verified runtime behavior or deployable layout')
        if stages is not None:
            output['stage_holds'] = holds
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('spec', type=Path)
    args = p.parse_args()
    print(json.dumps(solve(json.loads(args.spec.read_text())), indent=2))

if __name__ == '__main__': main()

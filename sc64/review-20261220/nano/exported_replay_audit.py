#!/usr/bin/env python3
"""Replay the exported sched JSON and restore addressed-plan CPU launch holds.

Offline only.  The sched files are the requested artifacts; the addressed plan
supplies the `cpu` fields that dag.py does not export.  No hardware is accessed.
"""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path('/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/integrated-20261214')
HERE = Path(__file__).resolve().parent
CASES = {
    'primary': (
        ROOT/'unified-planner-20261217/display320-20261218/run-m19/out/k32x3keep0-r51.5-console19-m32.addr.json',
        ROOT/'unified-planner-20261217/kernel-args-20261219/sched-k32x3keep0-r51.5-console19-m32.json'),
    'secondary': (
        ROOT/'unified-planner-20261217/out/k32x3keep0-r51.5-measured-m32.addr.json',
        ROOT/'opus-peer-20261218/sched-k32x3keep0-r51.5-measured-m32.json'),
}


def overlaps(iv):
    iv = sorted((x for x in iv if x[1] > x[0]), key=lambda x: (x[0], x[1], str(x[2])))
    adjacent = [(x, y) for x, y in zip(iv, iv[1:]) if x[1] > y[0]]
    all_pairs = []
    for i, x in enumerate(iv):
        for y in iv[i+1:]:
            if y[0] >= x[1]:
                break
            if x[0] < y[1] and y[0] < x[1]:
                all_pairs.append((x, y))
    return adjacent, all_pairs


def flex_failures(ops, late, starts, durations, kinds):
    rsp = sorted((starts[n], starts[n]+durations[n], n) for n in starts
                 if kinds[n] in ('rsp', 'pair'))
    nxt = {a[2]: b[0] for a, b in zip(rsp, rsp[1:])}
    bad = []
    for o in ops:
        i = o['id']
        if not o['flex'] or not late[i] or i not in nxt:
            continue
        required = starts[i]+o['dur']+o['late']
        if nxt[i] < required:
            bad.append((i, nxt[i], required, starts[i]))
    return bad


def run_case(label, addr_path, sched_path):
    addressed = json.loads(addr_path.read_text())
    exported = json.loads(sched_path.read_text())
    z, plan = addressed['problem'], addressed['plan']
    ops = z['ops']
    by_id = {o['id']: o for o in ops}
    ns = exported['nodes']
    issue = exported['issue_us']
    durations = [n['dur_us'] for n in ns]
    kinds = [n['kind'] for n in ns]
    # The export is topological; verify that rather than assuming it.
    if not all(p < i for i, n in enumerate(ns) for p, _ in n['pred']):
        raise AssertionError(label+' exported order is not topological')
    starts = [0]*len(ns)
    for i, n in enumerate(ns):
        for p, lag in n['pred']:
            need = starts[p]+(durations[p] if lag == 'dur' else issue if lag == 'issue' else lag)
            starts[i] = max(starts[i], need)
    by_name = {n['id']: i for i, n in enumerate(ns) if isinstance(n['id'], str)}
    planned_starts = {n['id']: n['planned_us'] for n in ns if isinstance(n['id'], str)}
    planned_durations = {n['id']: n['dur_us'] for n in ns if isinstance(n['id'], str)}
    planned_kinds = {n['id']: n['kind'] for n in ns if isinstance(n['id'], str)}

    # Reconstruct resource intervals at replay starts, including the omitted
    # RSP CPU launch holds from the addressed problem.
    busy = defaultdict(list)
    for i, n in enumerate(ns):
        k = n['kind']
        if k == 'load':
            busy['PI'].append((starts[i], starts[i]+n['dur_us'], n['id']))
            busy['CPU'].append((starts[i], starts[i]+issue, n['id']))
        elif k in ('cpu', 'sd'):
            busy['CPU'].append((starts[i], starts[i]+n['dur_us'], n['id']))
            if k == 'sd':
                busy['PI'].append((starts[i], starts[i]+n['dur_us'], n['id']))
        elif k in ('rsp', 'pair'):
            busy['RSP'].append((starts[i], starts[i]+n['dur_us'], n['id']))
            o = by_id.get(n['id'])
            if o and o.get('cpu'):
                busy['CPU'].append((starts[i], starts[i]+o['cpu'], n['id']))
    replay_overlaps = {u: overlaps(iv) for u, iv in busy.items()}

    # The same check at the addressed planned starts shows that the source plan
    # itself is legal; this distinguishes exporter/replay failure from a bad plan.
    planned_busy = defaultdict(list)
    for o in ops:
        i = o['id']
        a = plan['start'][i]
        if o['unit'] in ('CPU', 'SD'):
            planned_busy['CPU'].append((a, a+o['dur'], i))
        if o['unit'] == 'SD':
            planned_busy['PI'].append((a, a+o['dur'], i))
        if o['unit'] == 'RSP':
            planned_busy['RSP'].append((a, a+o['dur'], i))
            if o.get('cpu'):
                planned_busy['CPU'].append((a, a+o['cpu'], i))
    for b, j, t in plan['loads']:
        blk = next(x for x in z['blocks'] if x['id'] == b)
        planned_busy['PI'].append((t, t+blk['pi'], ('L', b, j)))
        planned_busy['CPU'].append((t, t+z['issue'], ('L', b, j)))
    planned_overlaps = {u: overlaps(iv) for u, iv in planned_busy.items()}

    replay_flex = flex_failures(ops, plan['late'], {n['id']: starts[i] for i, n in enumerate(ns)
                                                   if isinstance(n['id'], str)},
                                {n['id']: n['dur_us'] for i, n in enumerate(ns)
                                 if isinstance(n['id'], str)},
                                {n['id']: n['kind'] for i, n in enumerate(ns)
                                 if isinstance(n['id'], str)})
    planned_flex = flex_failures(ops, plan['late'], plan['start'],
                                 {o['id']: o['dur'] for o in ops},
                                 {o['id']: ('rsp' if o['unit'] == 'RSP' and '.pair' not in o['id'] else
                                            'pair' if o['unit'] == 'RSP' else o['unit'].lower()) for o in ops})
    end = starts[-1]
    planned_end = max(plan['start'][o['id']]+o['dur'] for o in ops)
    result = {
        'case': label, 'exported_nodes': len(ns), 'issue_us': issue,
        'planned_end_us': planned_end, 'exported_replay_end_us': end,
        'replay_delta_us': end-planned_end,
        'planned_cpu_adjacent_overlaps_with_holds': len(planned_overlaps['CPU'][0]),
        'replay_cpu_adjacent_overlaps_with_holds': len(replay_overlaps['CPU'][0]),
        'replay_cpu_all_pairs_with_holds': len(replay_overlaps['CPU'][1]),
        'replay_rsp_adjacent_overlaps': len(replay_overlaps['RSP'][0]),
        'replay_pi_adjacent_overlaps': len(replay_overlaps['PI'][0]),
        'planned_flex_swap_failures': len(planned_flex),
        'replay_flex_swap_failures': len(replay_flex),
        'first_replay_cpu_overlaps': replay_overlaps['CPU'][0][:5],
        'first_replay_flex_failures': replay_flex[:5],
    }
    print(json.dumps(result, indent=2, default=str))
    for name in ('stem0.Q.0', 'ngram.keys'):
        if name in by_name:
            i = by_name[name]
            print(name, 'planned', planned_starts[name], 'replay', starts[i],
                  'dur', durations[i], 'kind', kinds[i])
    for i, n in enumerate(ns):
        if n['id'] == ['L', 'stem1.U.3', 0]:
            print('stem1.U.3 load planned/replay', planned_starts.get(str(n['id'])), starts[i],
                  'CPU issue', issue)
    return result


def main():
    results = [run_case(label, *paths) for label, paths in CASES.items()]
    (HERE/'exported_replay_audit.json').write_text(json.dumps(results, indent=2, default=str)+'\n')


if __name__ == '__main__':
    main()

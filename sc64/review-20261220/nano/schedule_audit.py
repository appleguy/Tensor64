#!/usr/bin/env python3
"""Offline, read-only schedule audit. Writes only beside this script."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/integrated-20261214')
PRIMARY = ROOT / 'unified-planner-20261217/kernel-args-20261219/sched-k32x3keep0-r51.5-console19-m32.json'
SECOND = ROOT / 'opus-peer-20261218/sched-k32x3keep0-r51.5-measured-m32.json'
HERE = Path(__file__).resolve().parent


def merge(iv):
    out = []
    for a, b in sorted((a, b) for a, b in iv if b > a):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def overlap(iv, a, b):
    return sum(max(0, min(y, b) - max(x, a)) for x, y in iv)


def runs(iv, a, b):
    """Return busy runs and idle runs within [a,b), clipped to the interval."""
    points = {a, b}
    for x, y in iv:
        if x < b and y > a:
            points.add(max(a, x)); points.add(min(b, y))
    points = sorted(points)
    busy = []
    idle = []
    for x, y in zip(points, points[1:]):
        if y <= x:
            continue
        mid = (x + y) // 2
        (busy if any(p <= mid < q for p, q in iv) else idle).append((x, y))
    return merge(busy), merge(idle)


def load(path):
    d = json.loads(path.read_text())
    ns = d['nodes']
    by_i = {n['i']: n for n in ns}
    by_id = {n['id']: n for n in ns if isinstance(n['id'], str)}
    issue = d['issue_us']
    resources = defaultdict(list)
    for n in ns:
        a = n['planned_us']; b = a + n['dur_us']; k = n['kind']
        if k in ('rsp', 'pair'):
            resources['RSP'].append((a, b, n['id']))
        elif k == 'load':
            resources['PI'].append((a, b, n['id']))
            resources['CPU'].append((a, a + issue, n['id']))
        elif k == 'cpu':
            resources['CPU'].append((a, b, n['id']))
        elif k == 'sd':
            resources['CPU'].append((a, b, n['id']))
            resources['PI'].append((a, b, n['id']))
    for u in resources:
        resources[u] = merge([(a, b) for a, b, _ in resources[u]])
    return d, ns, by_i, by_id, resources


def check(path):
    d, ns, by_i, by_id, resources = load(path)
    issue = d['issue_us']
    bad = []
    for n in ns:
        a = n['planned_us']
        for p, lag in n['pred']:
            q = by_i[p]
            if lag == 'dur':
                need = q['planned_us'] + q['dur_us']
            elif lag == 'issue':
                need = q['planned_us'] + issue
            else:
                need = q['planned_us'] + lag
            if a < need:
                bad.append((n['i'], n['id'], p, q['id'], a, need, lag))
    overlaps = {}
    for u, iv in resources.items():
        # resources are merged, so check the original intervals separately below
        original = []
        for n in ns:
            a = n['planned_us']; b = a + n['dur_us']; k = n['kind']
            if u == 'RSP' and k in ('rsp', 'pair'):
                original.append((a, b, n['id']))
            elif u == 'PI' and (k == 'load' or k == 'sd'):
                original.append((a, b, n['id']))
            elif u == 'CPU' and k == 'cpu':
                original.append((a, b, n['id']))
            elif u == 'CPU' and k == 'sd':
                original.append((a, b, n['id']))
            elif u == 'CPU' and k == 'load':
                original.append((a, a + issue, n['id']))
        original.sort()
        overlaps[u] = [(x, y) for x, y in zip(original, original[1:]) if x[1] > y[0]]
    return d, ns, by_i, by_id, resources, bad, overlaps


def special_rows(path):
    d, ns, by_i, by_id, resources, bad, overlaps = check(path)
    special = ['embed', 'ngram.keys', 'ngram.sd', 'ngram.filter', 'ngram.gate']
    special += [f'{c}{v}.select' for v in range(1, 4) for c in 'ABCDE']
    special += ['join', 'sample']
    rows = []
    for name in special:
        n = by_id[name]; a = n['planned_us']; b = a + n['dur_us']
        rsp, rsp_idle = runs(resources['RSP'], a, b)
        pi, pi_idle = runs(resources['PI'], a, b)
        both = merge([(x, y) for x, y in resources['RSP'] for _ in [0]]) # unused placeholder
        # Intersect busy runs to get intervals where both resources are busy.
        both = []
        for x, y in resources['RSP']:
            for p, q in resources['PI']:
                if max(x, p) < min(y, q):
                    both.append((max(x, p), min(y, q)))
        both = merge(both)
        either = merge(resources['RSP'] + resources['PI'])
        _, either_idle = runs(either, a, b)
        row = {
            'node': name, 'start_us': a, 'end_us': b, 'dur_us': n['dur_us'],
            'rsp_busy_us': overlap(resources['RSP'], a, b),
            'rsp_idle_us': n['dur_us'] - overlap(resources['RSP'], a, b),
            'pi_busy_us': overlap(resources['PI'], a, b),
            'pi_idle_us': n['dur_us'] - overlap(resources['PI'], a, b),
            'both_busy_us': overlap(both, a, b),
            'either_busy_us': overlap(either, a, b),
            'neither_busy_us': n['dur_us'] - overlap(either, a, b),
            'rsp_runs': ';'.join(f'{x}-{y}' for x, y in rsp),
            'pi_runs': ';'.join(f'{x}-{y}' for x, y in pi),
            'either_idle_runs': ';'.join(f'{x}-{y}' for x, y in either_idle),
            'preds': ';'.join(f'{by_i[p]["id"]}:{lag}' for p, lag in n['pred']),
        }
        rows.append(row)
    return d, ns, by_i, by_id, resources, bad, overlaps, rows


def write_outputs():
    for label, path in [('primary', PRIMARY), ('secondary', SECOND)]:
        d, ns, by_i, by_id, resources, bad, overlaps, rows = special_rows(path)
        print(label, path)
        print('nodes', len(ns), 'kinds', dict(Counter(n['kind'] for n in ns)), 'issue_us', d['issue_us'])
        print('planned end', by_id['END']['planned_us'], 'pred violations', len(bad), 'resource overlaps', {u: len(v) for u, v in overlaps.items()})
        if bad:
            print('BAD', bad[:20])
        fields = list(rows[0])
        out = HERE / f'{label}-cpu-windows.csv'
        with out.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        for r in rows:
            print(r['node'], r['start_us'], r['end_us'], 'dur', r['dur_us'],
                  'RSP', r['rsp_busy_us'], 'PI', r['pi_busy_us'],
                  'both', r['both_busy_us'], 'either', r['either_busy_us'],
                  'either_idle', r['neither_busy_us'],
                  'rsp_runs', r['rsp_runs'], 'pi_runs', r['pi_runs'])
        print('wrote', out)


if __name__ == '__main__':
    write_outputs()

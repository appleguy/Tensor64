#!/usr/bin/env python3
"""W8/W6/W4 mixed-format search near a total bits/weight budget for Falcon-H1-Tiny (b-5fbif.22 step 3).

  falcon_mix_search.py SENSDIR --target 5.9 [--gran block|type|matrix] [--formats w8_g32,w6_g32,w4_g64]

Exact knapsack (DP over bytes, not a Lagrangian hull) on the per-unit dKL measured against the W8 g32 base
(sens.<fmt>.on.w8_g32.json). Units: 'block' = the 9 matrices of one layer, 'type' = one matrix type in all 24 layers,
'matrix' = (layer, type) with the block dKL split by the type share (product heuristic). Budget counts the W8 tied
head, scales and row bases (tick_falcon.mat_cost bytes). Prints the minimum additive dKL plan, its calibrated KL
(falcon_report.calibrate through measured uniform rows) and the accept bar verdict; writes SENSDIR/plans/mix_*.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import falcon_report as FR  # noqa: E402
import tick_falcon as T  # noqa: E402

TYPES, SHAPE, L = FR.TYPES, FR.SHAPE, T.LAYERS


def nbytes(f: str, types) -> int:
    return sum(T.mat_cost(f, *SHAPE[t])['bytes'] for t in types)


def build_units(sens: dict, formats: list[str], gran: str):
    """-> [(unit_key, covered [(layer, type)], {fmt: (dkl, bytes)})]; the base format has dkl 0."""
    base = formats[0]
    units = []

    def share(fmt, t):
        d = sens[fmt]
        sh = {tt: d[f'type:{tt}']['kl'] - d['base']['kl'] for tt in TYPES}
        tot = sum(sh.values())
        return sh[t] / tot if abs(tot) > 1e-12 else 1 / len(TYPES)

    def dk(fmt, key):
        return max(0.0, sens[fmt][key]['kl'] - sens[fmt]['base']['kl'])  # a noisy negative delta is not a gain

    if gran == 'block':
        for li in range(L):
            cov = [(li, t) for t in TYPES]
            units.append((li, cov, {f: (0.0 if f == base else dk(f, f'block{li}'), nbytes(f, TYPES)) for f in formats}))
    elif gran == 'type':
        for t in TYPES:
            cov = [(li, t) for li in range(L)]
            units.append((t, cov, {f: (0.0 if f == base else dk(f, f'type:{t}'), L * nbytes(f, [t])) for f in formats}))
    else:
        for li in range(L):
            for t in TYPES:
                units.append(((li, t), [(li, t)], {f: (0.0 if f == base else dk(f, f'block{li}') * share(f, t), nbytes(f, [t]))
                                                   for f in formats}))
    return units


def knapsack(units, budget_bytes: int, grain: int = 256):
    """Minimum total dKL with total bytes <= budget (cost rounded UP to grain bytes: never over budget)."""
    B = budget_bytes // grain
    INF = float('inf')
    best = np.full(B + 1, INF)
    best[0] = 0.0
    choice = []
    for _, _, opts in units:
        new = np.full(B + 1, INF)
        pick = np.zeros(B + 1, dtype=np.int16)
        names = list(opts)
        for k, f in enumerate(names):
            d, b = opts[f]
            c = -(-b // grain)
            if c > B:
                continue
            cand = np.full(B + 1, INF)
            cand[c:] = best[:B + 1 - c] + d
            m = cand < new
            new[m], pick[m] = cand[m], k
        best, choice = new, choice + [(names, pick)]
    j = int(np.argmin(best))
    if best[j] == INF:
        return None
    sel = {}
    for (key, _, opts), (names, pick) in zip(reversed(units), reversed(choice)):
        f = names[int(pick[j])]
        sel[key] = f
        j -= -(-opts[f][1] // grain)
    return sel, float(best.min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir', type=Path)
    ap.add_argument('--target', type=float, default=5.9)
    ap.add_argument('--gran', default='matrix', choices=['block', 'type', 'matrix'])
    ap.add_argument('--formats', default='w8_g32,w6_g32,w4_g64')
    ap.add_argument('--anchors-from', type=Path, nargs='*', default=[])
    a = ap.parse_args()
    formats = a.formats.split(',')
    sens = {f: json.loads((a.dir / f'sens.{f}.on.{FR.BASE}.json').read_text()) for f in formats[1:]}
    base_kl = next(iter(sens.values()))['base']['kl']
    total_params = FR.BODY_PARAMS + T.HEAD[1] * T.HEAD[2]
    head_bytes = T.mat_cost('w8_lpv_row', T.HEAD[1], T.HEAD[2])['bytes']
    budget = int(total_params * a.target / 8) - head_bytes
    units = build_units(sens, formats, a.gran)
    res = knapsack(units, budget)
    if res is None:
        print(json.dumps({'gran': a.gran, 'target_bpw': a.target, 'feasible_budget': False}))
        return
    sel, dkl = res
    plan = {}
    for key, cov, _ in units:
        for li, t in cov:
            plan[f'{li}.{t}'] = sel[key]
    tp = {(int(k.split('.')[0]), k.split('.')[1]): v for k, v in plan.items()}
    tp['default'] = FR.BASE
    r = T.plan_cost(tp, head='w8_lpv_row', kv='fp16')
    anchors = []
    for d in [a.dir, *a.anchors_from]:
        anchors += FR.uniform_anchors(d, {f: sens[f] for f in formats[1:]})
    pred = FR.calibrate(dkl, anchors, base_kl)
    hist = {}
    for f in plan.values():
        hist[f] = hist.get(f, 0) + 1
    name = f'mix_{a.gran}_{a.target:g}'
    (a.dir / 'plans').mkdir(exist_ok=True)
    (a.dir / 'plans' / f'{name}.json').write_text(json.dumps(plan, indent=0))
    print(json.dumps({'plan': name, 'gran': a.gran, 'formats': hist, 'bpw_total': r['bpw'], 'bytes': r['bytes'],
                      'fits_64MiB': r['bytes'] <= 64 * 2 ** 20, 'additive_dkl': round(dkl, 5),
                      'predicted_kl': round(pred, 5), 'accept_bar_kl': 0.0025, 'anchors': anchors}))


if __name__ == '__main__':
    main()

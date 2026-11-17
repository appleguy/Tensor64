#!/usr/bin/env python3
"""Mixed-precision bit allocation for Monad under a Tick ms/token budget (b-5fbif.8).

  alloc.py --out DIR --base w4_g32 --choices w2o_g32,w3_g32,w4_g32,w8_g32 --target-bpw 3.55 [--gran block|matrix]

Inputs: DIR/sens.<fmt>.on.<base>.json from n64_sweep.py --sens (KL vs FP32 with one block, or one matrix type in all
blocks, switched from base to fmt). Additive model: dKL(plan) = sum over blocks of (KL(block l -> f) - KL(base)).
'matrix' granularity splits a block's dKL over its 7 matrices in proportion to the per-type dKL (product-form
heuristic). Lagrangian relaxation: each unit picks argmin dKL + lambda * PI ms; lambda bisected to meet the budget.
Cost = PI FLOOR ms from tick_plan_price (the token is PI-bound for every candidate; checked by plan_cost).
Writes DIR/plans/<name>.json ({"layer.type": fmt}) and prints the Tick price of the plan.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tick_plan_price as T  # noqa: E402

TYPES = [m[0] for m in T.MATS]
SHAPE = {n: (o, i) for n, o, i in T.MATS}


def unit_cost(f: str, types) -> float:
    return sum(T.mat_cost(f, *SHAPE[t])['pi_ms'] for t in types)


def load_sens(out: Path, base: str, choices, tag: str = ''):
    """Returns {fmt: {'base':..., 'block<l>': ..., 'type:<t>': ...}}; 4-block group files (grp<l0>) are expanded so
    each block of a group carries dKL/G (additive model)."""
    s = {}
    for f in choices:
        if f == base:
            continue
        p = out / f'sens.{f}.on.{base}{tag}.json'
        d = json.loads(p.read_text())
        grp = sorted(int(k[3:]) for k in d if k.startswith('grp'))
        if grp:
            G = grp[1] - grp[0]
            for g0 in grp:
                for li in range(g0, g0 + G):
                    d[f'block{li}'] = {'kl': d['base']['kl'] + (d[f'grp{g0}']['kl'] - d['base']['kl']) / G}
        if 'base' not in d or any(f'block{li}' not in d for li in range(64)):
            raise SystemExit(f'incomplete sensitivity file {p}')
        s[f] = d
    return s


def units(sens, base, choices, gran):
    """-> list of (key, {fmt: (dkl, ms)}) where key is a layer index (block) or (layer, type)."""
    res = []
    for li in range(64):
        if gran == 'block':
            opts = {base: (0.0, unit_cost(base, TYPES))}
            for f, d in sens.items():
                opts[f] = (d[f'block{li}']['kl'] - d['base']['kl'], unit_cost(f, TYPES))
            res.append((li, opts))
        else:
            for t in TYPES:
                opts = {base: (0.0, unit_cost(base, [t]))}
                for f, d in sens.items():
                    tshare = {tt: d[f'type:{tt}']['kl'] - d['base']['kl'] for tt in TYPES}
                    tot = sum(tshare.values())
                    w = tshare[t] / tot if abs(tot) > 1e-12 else 1 / 7
                    opts[f] = ((d[f'block{li}']['kl'] - d['base']['kl']) * w, unit_cost(f, [t]))
                res.append(((li, t), opts))
    return res


def solve(us, budget_ms):
    def pick(lam):
        sel = {k: min(o, key=lambda f: o[f][0] + lam * o[f][1]) for k, o in us}
        return sel, sum(dict(us)[k][f][1] for k, f in sel.items()), sum(dict(us)[k][f][0] for k, f in sel.items())
    lo, hi = 0.0, 1.0
    while pick(hi)[1] > budget_ms and hi < 1e9:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        if pick(mid)[1] > budget_ms:
            lo = mid
        else:
            hi = mid
    return pick(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--base', default='w4_g32')
    ap.add_argument('--choices', default='w2o_g32,w3_g32,w4_g32,w8_g32')
    ap.add_argument('--target-bpw', type=float, required=True); ap.add_argument('--gran', default='block')
    ap.add_argument('--head', default='w8_lpv_row'); ap.add_argument('--kv', default='int8_h64')
    ap.add_argument('--name', default=None); ap.add_argument('--tag', default='.g4.n32')
    a = ap.parse_args()
    choices = a.choices.split(',')
    sens = load_sens(a.out, a.base, choices, a.tag)
    us = units(sens, a.base, choices, a.gran)
    # budget: body PI ms of a uniform plan at the target bits/weight (interpolated between the uniform formats)
    body_params = sum(o * i for _, o, i in T.MATS) * 64
    budget = body_params * a.target_bpw / 8 * T.PI_TICKS_PER_BYTE / T.TICKS_PER_MS
    sel, ms, dkl = solve(us, budget)
    plan = {}
    for k, f in sel.items():
        if a.gran == 'block':
            for t in TYPES:
                plan[f'{k}.{t}'] = f
        else:
            plan[f'{k[0]}.{k[1]}'] = f
    name = a.name or f'alloc_{a.gran}_{a.target_bpw:g}'
    (a.out / 'plans').mkdir(exist_ok=True)
    pf = a.out / 'plans' / f'{name}.json'
    pf.write_text(json.dumps(plan, indent=0))
    tp = {(int(k.split('.')[0]), k.split('.')[1]): v for k, v in plan.items()}
    tp['default'] = a.base
    r = T.plan_cost(tp, head=a.head, kv=a.kv)
    hist = {}
    for f in plan.values():
        hist[f] = hist.get(f, 0) + 1
    print(json.dumps({'plan': str(pf), 'predicted_dkl_additive': round(dkl, 4), 'body_pi_ms': round(ms, 1),
                      'budget_ms': round(budget, 1), 'formats': hist, 'tick': {k: r[k] for k in ('bpw', 'token_ms', 'bound', 'pi_ms', 'rsp_ms', 'attention_ms')}}))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Tables and mixed-precision allocation for the Falcon-H1 N64 quant study (b-5fbif.11).

  falcon_report.py DIR                 -> markdown: variant table, sensitivity, Tick price of uniform formats
  falcon_report.py DIR --alloc 3,4,5   -> also allocate plans at those average bits/weight (Lagrangian over
                                          per-block sensitivity, cost = tick_falcon PI ms) and write DIR/plans/*.json

Sensitivity files come from `falcon_n64.py --sens FMT --sens-base BASE`; the additive model is the same as
alloc.py (b-5fbif.8): dKL(block->f) - dKL(base) per block, one format per block.

b-5fbif.22 finding: the plain additive sum is NOT a KL prediction. Switching every block to one format measured
KL 1.30x (W4), 1.38x (W3), 2.21x (W2o) the sum of the per-block deltas, and summing the 9 per-type deltas instead of
the 24 per-block deltas gives a 1.6x different answer for the same W2o plan (7.67 vs 4.82). Format packing, scales
and plan dispatch are correct (test_falcon_alloc.py). `allocate` therefore reports `predicted_kl`, the additive sum
mapped through a log-log curve through the measured uniform-format points (`calibrate`), and `feasible` against
`max_kl`. The old 4 bpw plan was 198 W2o + 18 W3 matrices (a 4 bpw total with the W8 tied head leaves the body ~3 bpw),
additive 4.05, measured 9.92; the calibrated prediction is within ~15 percent and flags it infeasible.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tick_falcon as T  # noqa: E402

TYPES = [m[0] for m in T.MATS]
SHAPE = {n: (o, i) for n, o, i in T.MATS}
BODY_PARAMS = sum(o * i for _, o, i in T.MATS) * T.LAYERS
BASE = 'w8_g32'
EXPECTED_SENS = frozenset({'w4_g64', 'w3_g32', 'w2o_g16'})


def variant_table(out: Path) -> list[str]:
    summ = {}
    for f in sorted(out.glob('summary.*.json')):
        for k, v in json.loads(f.read_text()).items():
            if k == 'fp32' or 'spec' not in v:
                continue
            summ[k] = v
    fp = None
    for f in sorted(out.glob('summary.*.json')):
        d = json.loads(f.read_text())
        if 'fp32' in d:
            fp = d['fp32']
            break
    lines = ['| variant | fmt | quant | KV | state | bpb | d bpb | KL | top-1 | PC match / exact of 30 | bytes | Historical Tick ms (embedded snapshot) | bound | where it fits |',
             '|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---|---|']
    for k, v in sorted(summ.items(), key=lambda kv: kv[1].get('kl', 9e9)):
        s = v['spec']
        b = v.get('bytes') or (v.get('tick') or {}).get('bytes')
        t = v.get('tick') or {}
        # Outlier overhead is not represented by the uniform Tick model.
        unpriced = float(s.get('ol', 0)) > 0
        price = 'unpriced' if unpriced else (f"{t['token_ms']:,.0f}" if 'token_ms' in t else 'unpriced')
        if not unpriced and 'token_ms' in t and (t.get('unpriced') or s.get('fmt') in T.UNPRICED_DECODE):
            price = f"partial {price}"
        if s.get('had') == '1' and v.get('tick_price_revision') != '8af178d62':
            price = 'stale; recompute'
        size = 'unpriced' if unpriced else (f"{b:,}" if b else 'unpriced')
        lines.append(f"| {k} | {s['fmt']}{'+had' if s.get('had') == '1' else ''} | {s['q']}{'+ol' + str(s['ol']) if unpriced else ''} "
                     f"| {s['kv']} | {s['ssm']} | {v['bpb']:.4f} | {v['bpb'] - fp['bpb']:+.4f} | {v.get('kl', float('nan')):.4f} "
                     f"| {v.get('top1', 0):.3f} | {v.get('pc_match', 0):.3f} / {v.get('pc_exact', 0)} "
                     f"| {size} | {price} | {t.get('bound', '') if not unpriced else 'unpriced'} | {t.get('fits', '') if not unpriced else 'unknown'} |")
    return lines


def tick_grid() -> list[str]:
    lines = ['| body format | bpw incl. head | bytes | PI ms | SP DMA ms | accounted RSP ms | attention ms (fp16 KV / int8_h64) | token ms, fp16 KV | token ms, int8_h64 KV | bound |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    # Compare on the same tied W8 head, including the partial codebook rows.
    for f in (key for key in T.PRICE if key not in {'fp32', 't158_row'}):
        head = 'w8_lpv_row'
        a = T.plan_cost({'default': f}, head=head, kv='fp16')
        b = T.plan_cost({'default': f}, head=head, kv='int8_h64')
        prefix = "partial " if a["unpriced"] else ""
        lines.append(f"| {f} | {a['bpw']:.2f} | {a['bytes']:,} | {a['pi_ms']:,.0f} | {a['sp_ms']:,.0f} | "
                     f"{a['rsp_ms'] if a['rsp_ms'] is not None else 0:,.0f} | {a['attention_ms']:,.0f} / {b['attention_ms']:,.0f} "
                     f"| {prefix}{a['token_ms']:,.0f} | {prefix}{b['token_ms']:,.0f} | {a['bound']} |")
    return lines


def load_sens(out: Path) -> dict:
    s = {}
    for p in out.glob(f'sens.*.on.{BASE}.json'):
        s[p.name.split('.')[1]] = json.loads(p.read_text())
    return s


def block_cost(f: str) -> float:
    return sum(T.mat_cost(f, *SHAPE[t])['pi_ms'] for t in TYPES)


def additive_sum(sens_f: dict, per: str = 'block') -> float:
    """Sum of per-unit dKL (all blocks, or all matrix types) when every unit switches to this format."""
    keys = [f'block{li}' for li in range(T.LAYERS)] if per == 'block' else [f'type:{t}' for t in TYPES]
    return sum(sens_f[k]['kl'] - sens_f['base']['kl'] for k in keys)


def calibrate(additive: float, anchors: list[tuple[float, float]], base: float = 0.0) -> float:
    """Map an additive dKL sum to a KL prediction through measured (additive sum, measured dKL) anchors, log-log
    piecewise linear, through the origin below the first anchor and with the last slope above the last one."""
    import math
    pts = sorted(a for a in anchors if a[0] > 0 and a[1] > 0)
    if additive <= 0 or not pts:
        return max(additive, 0.0) + base
    if len(pts) == 1:
        return base + additive * pts[0][1] / pts[0][0]
    if additive <= pts[0][0]:
        return base + additive * pts[0][1] / pts[0][0]
    lx = math.log(additive)
    i = next((k for k in range(1, len(pts)) if additive <= pts[k][0]), len(pts) - 1)
    (x0, y0), (x1, y1) = pts[i - 1], pts[i]
    slope = (math.log(y1) - math.log(y0)) / (math.log(x1) - math.log(x0))
    return base + math.exp(math.log(y0) + slope * (lx - math.log(x0)))


def uniform_anchors(out: Path, sens: dict) -> list[tuple[float, float]]:
    """(additive block sum, measured dKL vs the W8 base) for each format with a measured whole-model uniform row."""
    meas = {}
    for f in sorted(out.glob('summary.*.json')):
        for v in json.loads(f.read_text()).values():
            sp = v.get('spec') if isinstance(v, dict) else None
            if sp and not sp.get('plan') and sp.get('fmt') in sens and sp.get('mac') == 'exact' \
                    and float(sp.get('ol', 0)) == 0 and sp.get('had', '0') != '1' and 'kl' in v:
                meas.setdefault(sp['fmt'], v['kl'])
    return [(additive_sum(sens[f]), m - sens[f]['base']['kl']) for f, m in meas.items()]


def allocate(out: Path, target: float, sens: dict, max_kl: float = 0.0025) -> dict | None:
    # Refuse incomplete grids; a missing format is not evidence for excluding it.
    if not EXPECTED_SENS.issubset(sens):
        return None
    need = {f: sens[f] for f in sorted(EXPECTED_SENS)}
    if any('base' not in d or any(f'block{li}' not in d for li in range(T.LAYERS)) for d in need.values()):
        return None
    us = []
    for li in range(T.LAYERS):
        opts = {BASE: (0.0, block_cost(BASE))}
        for f, d in need.items():
            opts[f] = (d[f'block{li}']['kl'] - d['base']['kl'], block_cost(f))
        us.append((li, opts))
    # Target is total packed bits per weight, including the tied head and all scales.
    head = T.mat_cost('w8_lpv_row', T.HEAD[1], T.HEAD[2])
    total_params = BODY_PARAMS + T.HEAD[1] * T.HEAD[2]
    budget = (total_params * target / 8 - head['bytes']) * T.PI_TICKS_PER_BYTE / T.TICKS_PER_MS

    def pick(lam):
        sel = {k: min(o, key=lambda f: o[f][0] + lam * o[f][1]) for k, o in us}
        return sel, sum(dict(us)[k][f][1] for k, f in sel.items()), sum(dict(us)[k][f][0] for k, f in sel.items())

    lo, hi = 0.0, 1.0
    while pick(hi)[1] > budget and hi < 1e9:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        if pick(mid)[1] > budget:
            lo = mid
        else:
            hi = mid
    sel, ms, dkl = pick(hi)
    anchors = uniform_anchors(out, need)
    base_kl = next(iter(need.values()))['base']['kl']
    pred = calibrate(dkl, anchors, base_kl)
    plan = {}
    for li, f in sel.items():
        for t in TYPES:
            plan[f'{li}.{t}'] = f
    (out / 'plans').mkdir(exist_ok=True)
    pf = out / 'plans' / f'alloc_b{target:g}.json'
    pf.write_text(json.dumps(plan, indent=0))
    tp = {(int(k.split('.')[0]), k.split('.')[1]): v for k, v in plan.items()}
    tp['default'] = BASE
    r = T.plan_cost(tp, head='w8_lpv_row', kv='int8_h64')
    hist = {}
    for f in plan.values():
        hist[f] = hist.get(f, 0) + 1
    return {'plan': str(pf), 'predicted_dkl_additive': round(dkl, 4), 'predicted_kl': round(pred, 4),
            'max_kl': max_kl, 'feasible': bool(pred <= max_kl and r['bytes'] * 8 <= total_params * target),
            'calibration_anchors': [(round(a, 4), round(m, 4)) for a, m in sorted(anchors)],
            'body_pi_ms': round(ms, 1),
            'body_budget_ms': round(budget, 1), 'target_total_bpw': target,
            'within_budget': r['bytes'] * 8 <= total_params * target, 'formats': hist,
            'tick': {k: r[k] for k in ('bpw', 'bytes', 'token_ms', 'bound', 'fits', 'pi_ms', 'rsp_ms')}}


def sens_table(out: Path) -> list[str]:
    sens = load_sens(out)
    if not sens:
        return []
    lines = ['| matrix type | ' + ' | '.join(f'dKL {f} on {BASE}' for f in sens) + ' |',
             '|---|' + '---:|' * len(sens)]
    for t in TYPES:
        cells = []
        for f, d in sens.items():
            v = d.get(f'type:{t}', {}).get('kl', float('nan'))
            cells.append(f'{v - d["base"]["kl"]:+.4f}')
        lines.append(f'| {t} | ' + ' | '.join(cells) + ' |')
    lines.append('')
    lines.append('| block | ' + ' | '.join(f'dKL {f}' for f in sens) + ' |')
    lines.append('|---|' + '---:|' * len(sens))
    rank = sorted(range(T.LAYERS), key=lambda li: -sum((d.get(f'block{li}', {}).get('kl', 0) - d['base']['kl']) for d in sens.values()))
    for li in rank:
        cells = [f'{d.get(f"block{li}", {}).get("kl", float("nan")) - d["base"]["kl"]:+.4f}' for d in sens.values()]
        lines.append(f'| {li} | ' + ' | '.join(cells) + ' |')
    return lines


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('dir', type=Path)
    ap.add_argument('--alloc', default='')
    a = ap.parse_args()
    print('## Variants\n')
    print('\n'.join(variant_table(a.dir)))
    print('\n## Sensitivity\n')
    print('\n'.join(sens_table(a.dir)) or '(none)')
    print('\n## Tick price of uniform formats (SIM-TICK, ctx 64)\n')
    print('\n'.join(tick_grid()))
    if a.alloc:
        sens = load_sens(a.dir)
        for target in [float(x) for x in a.alloc.split(',')]:
            r = allocate(a.dir, target, sens)
            print(f'\n### alloc {target:g} bpw\n')
            print(json.dumps(r, indent=1) if r else 'insufficient sensitivity files')


if __name__ == '__main__':
    main()

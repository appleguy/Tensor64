#!/usr/bin/env python3
"""Tables and mixed-precision allocation for the Falcon-H1 N64 quant study (b-5fbif.11).

  falcon_report.py DIR                 -> markdown: variant table, sensitivity, Tick price of uniform formats
  falcon_report.py DIR --alloc 3,4,5   -> also allocate plans at those average bits/weight (Lagrangian over
                                          per-block sensitivity, cost = tick_falcon PI ms) and write DIR/plans/*.json

Sensitivity files come from `falcon_n64.py --sens FMT --sens-base BASE`; the additive model is the same as
alloc.py (b-5fbif.8): dKL(block->f) - dKL(base) per block, one format per block.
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


def allocate(out: Path, target: float, sens: dict) -> dict | None:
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
    return {'plan': str(pf), 'predicted_dkl_additive': round(dkl, 4), 'body_pi_ms': round(ms, 1),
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

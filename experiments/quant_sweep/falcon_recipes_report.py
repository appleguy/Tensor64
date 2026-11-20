#!/usr/bin/env python3
"""Markdown tables from falcon_recipes.py outputs.  falcon_recipes_report.py WORKDIR sens|mix [mix.TAG.json]"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tick_falcon as T  # noqa: E402

SHAPE = {n: (o, i) for n, o, i in T.MATS}
SLICE_ROWS = {'in_z': 768, 'in_x': 768, 'in_B': 64, 'in_C': 64, 'in_dt': 24}


def part_weights(p):
    if p == 'head':
        return 32768 * 512
    if p in SHAPE:
        return 24 * SHAPE[p][0] * SHAPE[p][1]
    if p in SLICE_ROWS:
        return 24 * SLICE_ROWS[p] * 512
    n = {'band_first4': 4, 'band_mid': 16, 'band_last4': 4}[p]
    return n * sum(o * i for _, o, i in T.MATS)


def sens(w: Path):
    res = {}
    for f in w.glob('sens.*.json'):
        res.update(json.loads(f.read_text()))
    base = res['w8_base']
    rows = []
    for fmt in ('w4s_g32', 'w3_g32'):
        for k, v in res.items():
            if k.endswith('@' + fmt):
                p = k.split('@')[0]
                rows.append((fmt, p, v))
    out = []
    for fmt in ('w4s_g32', 'w3_g32'):
        out += [f'\n**{fmt}** (all else W8 g32; base KL {base["kl"]:.4f}, top-1 {base["top1"]:.3f}, cont-lp {base["cont_lp"]:.3f}; FP32 cont-lp {res["fp32"]["cont_lp"]:.3f})\n',
                '| rank | part | weights | dKL vs W8 base | KL | top-1 | cont-lp | d cont-lp vs FP32 | exact/24 | dKL per 1M weights |',
                '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        rs = sorted([r for r in rows if r[0] == fmt], key=lambda r: -(r[2]['kl'] - base['kl']))
        for i, (_, p, v) in enumerate(rs, 1):
            n = part_weights(p)
            d = v['kl'] - base['kl']
            out.append(f'| {i} | {p} | {n:,} | {d:+.4f} | {v["kl"]:.4f} | {v["top1"]:.3f} | {v["cont_lp"]:.3f} | {v["delta_lp"]:+.3f} '
                       f'| {v["exact_vs_fp32"]} | {d / n * 1e6:.5f} |')
    return '\n'.join(out)


if __name__ == '__main__':
    print(sens(Path(sys.argv[1])))

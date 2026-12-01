#!/usr/bin/env python3
"""Exact W6 group64 packing contract for Pebble-25M, from the pinned header.

This is the artifact an RSP signed-W6 decoder prototype must match byte for byte.
Everything is derived from the pinned safetensors shapes, not from prose:
  code_B  = rows * ceil(K/64) * 64 * 6 // 8      (padded to whole 64-code groups)
  scale_B = rows * ceil(K/64) * 2                (one binary16 per group per row)
  pad_B   = rows * (ceil(K/64)*64 - K) * 6 // 8

A full group is 48 bytes. A K that is not a multiple of 64 therefore carries a
partial *tail group*: the tail's real codes plus zero pad inside the same 48 bytes.
Which matrices have tails is the thing this file settles.
"""
from __future__ import annotations
import json, math
from pathlib import Path

HDR = Path('/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-slm-codesign-20261120/'
           'headers/basically-ai__Pebble-25M.json')
FLOOR = Path('/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble25-quality-20261121/'
             'PEBBLE25_128_PI_FLOOR.json')
OUT = Path(__file__).resolve().parent
BITS = 6
GROUP = 64


def main():
    hdr = json.loads(HDR.read_text())
    assert hdr['revision'] == '9abce57d0017d9eb2f344579edf7bd09a61e6b0f'
    tensors = hdr['tensors']

    names = [n for n in tensors if n.endswith('.weight') and (
        n == 'wte.weight' or (n.startswith('blocks.') and n.endswith(
            ('.in_proj.weight', '.out_proj.weight', '.wqkv.weight',
             '.wo.weight', '.fc1.weight', '.fc2.weight'))))]
    names.sort()

    rows = []
    for n in names:
        R, K = tensors[n]['shape']
        groups = math.ceil(K / GROUP)
        tail = groups * GROUP - K
        code_B = R * groups * GROUP * BITS // 8
        scale_B = R * groups * 2
        pad_B = R * tail * BITS // 8
        rows.append(dict(
            tensor=n, rows=R, K=K, groups_per_row=groups,
            full_group_bytes=GROUP * BITS // 8,
            tail_codes=tail, tail_real_bytes=tail * BITS // 8,
            tail_group_bytes=(GROUP * BITS // 8) if tail else 0,
            code_B=code_B, scale_B=scale_B, pad_B=pad_B, total_B=code_B + scale_B,
        ))

    code_total = sum(r['code_B'] for r in rows)
    scale_total = sum(r['scale_B'] for r in rows)
    pad_total = sum(r['pad_B'] for r in rows)

    floor = {s['bits']: s for s in json.loads(FLOOR.read_text())['scenarios']}[BITS]
    assert code_total == floor['full_unique_matrix_codes_B'], (code_total, floor['full_unique_matrix_codes_B'])
    assert scale_total == floor['all_matrix_scale_F16_B']
    assert pad_total == floor['matrix_tail_code_padding_B']

    tailed = [r for r in rows if r['tail_codes']]
    clean = [r for r in rows if not r['tail_codes']]

    out = dict(
        schema='t64.pebble25.w6.group64.packing-contract.v1',
        revision=hdr['revision'], bits=BITS, group=GROUP,
        group_bytes=GROUP * BITS // 8,
        derived_from='pinned safetensors header shapes only',
        cross_check='totals asserted equal to the Web lane PI floor W6 scenario',
        totals=dict(code_B=code_total, scale_F16_B=scale_total, tail_pad_B=pad_total,
                    pad_share_of_code=round(pad_total / code_total, 6),
                    tensors=len(rows)),
        matrices=rows,
        tail_summary=dict(
            with_tail=sorted({r['K'] for r in tailed}),
            exact_multiples=sorted({r['K'] for r in clean}),
            tailed_tensors=[r['tensor'] for r in tailed],
            per_row_tail_group_bytes=GROUP * BITS // 8,
            real_codes_in_tail=32,
            note='a tail row wastes pad_bytes but the trailing group still occupies a full 48 B group',
        ),
    )
    (OUT / 'PEBBLE25_W6_GROUP64_CONTRACT.json').write_text(json.dumps(out, indent=2) + '\n')

    lines = ['# Pebble-25M W6 group64 packing contract', '',
             f'Pinned rev `{hdr["revision"]}`. Full group = {GROUP*BITS//8} B '
             f'({GROUP} signed {BITS}-bit codes). Derived from header shapes only;',
             'totals asserted equal to the Web lane PI floor W6 scenario.', '',
             f'code {code_total:,} B | scales {scale_total:,} B | tail pad {pad_total:,} B '
             f'({100*pad_total/code_total:.2f}% of codes)', '',
             '| tensor | rows | K | groups | tail codes | code B | scale B | pad B |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| `{r['tensor']}` | {r['rows']} | {r['K']} | {r['groups_per_row']} | "
                     f"{r['tail_codes']} | {r['code_B']:,} | {r['scale_B']:,} | {r['pad_B']:,} |")
    lines += ['', f"**K with a tail:** {sorted({r['K'] for r in tailed})}",
              f"**K exact on 64:** {sorted({r['K'] for r in clean})}",
              '', f"({len(tailed)} of {len(rows)} matrices carry a tail.)"]
    (OUT / 'PEBBLE25_W6_GROUP64_CONTRACT.md').write_text('\n'.join(lines) + '\n')

    print(f"code {code_total:,}  scales {scale_total:,}  pad {pad_total:,} "
          f"({100*pad_total/code_total:.2f}% of codes)")
    print('tailed K:', sorted({r['K'] for r in tailed}), ' exact K:', sorted({r['K'] for r in clean}))
    print('tailed matrices:', len(tailed), 'of', len(rows))
    for r in tailed:
        print(f"  {r['tensor']:34s} rows {r['rows']:5d} K {r['K']:4d} tail {r['tail_codes']:2d} "
              f"pad {r['pad_B']:,} B")
    return out


if __name__ == '__main__':
    main()

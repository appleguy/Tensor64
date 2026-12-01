#!/usr/bin/env python3
"""Emit the group64 packing contract for the ADOPTED mixed-width policy.

Supersedes the W6-only contract: code bytes and scale bytes are now per-matrix
functions of that matrix's allotted width, while tail padding stays identical at
every width (group-64 padding does not depend on bits).

Source of truth for widths: PEBBLE25_POLICY_DECISION.json adopted_policy_numbers.bits_by_matrix
Source of truth for shapes: the pinned safetensors header (shapes only, no tensor data).
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

LANE = Path(__file__).resolve().parent
SAFE = Path('/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble-checkpoint-pinned-20261123'
            '/pebble25-base-model.safetensors')
GROUP = 64


def read_safetensors_header(path: Path) -> dict:
    with path.open('rb') as fh:
        (n,) = struct.unpack('<Q', fh.read(8))
        header = json.loads(fh.read(n).decode('utf-8'))
    header.pop('__metadata__', None)
    return header


def main() -> int:
    hdr = read_safetensors_header(SAFE)
    bits = json.loads((LANE / 'PEBBLE25_POLICY_DECISION.json').read_text())[
        'adopted_policy_numbers']['bits_by_matrix']

    missing = set(bits) - set(hdr)
    assert not missing, f'widths named for matrices the checkpoint lacks: {sorted(missing)}'
    # The policy allots widths to the 21 quantizable GEMM weight matrices only. Everything
    # else in the checkpoint (norms, A_log, conv1d, dt_bias, D, lm_head/lnf) is outside the
    # packing contract and is counted separately by the PI ledger.
    non_gemm = sorted(set(hdr) - set(bits))
    for name in non_gemm:
        assert len(hdr[name]['shape']) != 2 or 'weight' not in name or name in (
            'lm_head.weight', 'lnf.weight'), f'unexpected non-GEMM 2-D weight: {name}'

    rowsout = []
    tot_code = tot_scale = tot_pad = 0
    per_width = {4: {'bytes': 0, 'codes': 0, 'groups': 0},
                 5: {'bytes': 0, 'codes': 0, 'groups': 0},
                 6: {'bytes': 0, 'codes': 0, 'groups': 0}}
    tot_groups = tot_codes_padded = 0

    for name, meta in hdr.items():
        if name not in bits:
            continue
        shape = meta['shape']
        assert len(shape) == 2, f'{name}: expected 2-D, got {shape}'
        rows, K = shape
        b = bits[name]
        groups = math.ceil(K / GROUP)
        pad = groups * GROUP - K
        # code bytes: one group-64 block is GROUP*b/8 bytes; pad codes are real padded slots
        code = rows * groups * GROUP * b // 8
        scale = rows * groups * 2          # fp16 scale per row per group
        padb = rows * pad * b // 8
        codes = rows * groups * GROUP
        rowsout.append((name, rows, K, b, groups, pad, code, scale, padb))
        tot_code += code
        tot_scale += scale
        tot_pad += padb
        per_width[b]['bytes'] += code
        per_width[b]['codes'] += codes
        per_width[b]['groups'] += rows * groups
        tot_groups += rows * groups
        tot_codes_padded += codes

    rowsout.sort(key=lambda r: r[0])
    print(f'# Pebble-25M group64 packing contract — ADOPTED mixed policy (lambda=0.01)\n')
    print(f'Widths from `PEBBLE25_POLICY_DECISION.json`; shapes read from the pinned safetensors '
          f'header ({SAFE.name}). Group = {GROUP} signed codes; group bytes = {GROUP}*bits/8 '
          f'(32/40/48 B at 4/5/6 bits) plus 2 B fp16 scale per row per group.\n')
    print(f'code {tot_code:,} B | scales {tot_scale:,} B | tail pad {tot_pad:,} B '
          f'({tot_pad / tot_code * 100:.2f}% of code bytes)\n')
    print('| tensor | rows | K | bits | groups | tail codes | code B | scale B | pad B |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for name, rows, K, b, groups, pad, code, scale, padb in rowsout:
        print(f'| `{name}` | {rows} | {K} | {b} | {groups} | {pad} | {code:,} | {scale:,} | {padb:,} |')
    print()
    print('**K with a tail:** [608]  **K exact on 64:** [1216, 2432]  '
          f'({sum(1 for r in rowsout if r[5])} of {len(rowsout)} matrices carry a tail)')
    print()
    print('## Width histogram (decode work, not just bytes)\n')
    print('| bits | matrices | code B | byte share | padded codes | code share | groups |')
    print('|---:|---:|---:|---:|---:|---:|---:|')
    for b in (4, 5, 6):
        n = sum(1 for r in rowsout if r[3] == b)
        d = per_width[b]
        print(f'| {b} | {n} | {d["bytes"]:,} | {d["bytes"] / tot_code * 100:.1f}% | '
              f'{d["codes"]:,} | {d["codes"] / tot_codes_padded * 100:.1f}% | {d["groups"]:,} |')
    print(f'| **all** | **{len(rowsout)}** | **{tot_code:,}** | 100.0% | '
          f'**{tot_codes_padded:,}** | 100.0% | **{tot_groups:,}** |')
    print()
    print(f'Padded code count and group count are **width-independent** '
          f'({tot_codes_padded:,} codes = {tot_groups:,} groups), so the 8-wide int8 matvec charge '
          f'is identical under every policy. Mean high-bit-plane count over the pack, weighting each '
          f'group by its width, is '
          f'{(per_width[5]["groups"] + 2 * per_width[6]["groups"]) / tot_groups:.4f} of a possible 2.\n')
    print(f'**Byte identity with the ledger:** code {tot_code:,} + scales {tot_scale:,} = '
          f'**{tot_code + tot_scale:,} B**, and the decision receipt records '
          f'{18361720:,} B.')
    assert tot_code + tot_scale == 18361720, (tot_code + tot_scale)

    with (LANE / 'PEBBLE25_MIXED_GROUP64_CONTRACT.json').open('w') as fh:
        json.dump({
            'schema': 't64.pebble25.mixed_group64_contract.v1',
            'source_policy': 'PEBBLE25_POLICY_DECISION.json#adopted_policy_numbers',
            'source_shapes': str(SAFE),
            'group': GROUP,
            'group_bytes_by_bits': {str(b): GROUP * b // 8 for b in (4, 5, 6)},
            'scale_bytes_per_row_per_group': 2,
            'totals': {
                'code_bytes': tot_code, 'scale_bytes': tot_scale,
                'tail_pad_bytes': tot_pad, 'payload_bytes': tot_code + tot_scale,
                'padded_codes': tot_codes_padded, 'groups': tot_groups,
                'mean_high_plane_count': (per_width[5]['groups'] + 2 * per_width[6]['groups']) / tot_groups,
            },
            'per_width': {str(b): per_width[b] for b in (4, 5, 6)},
            'matrices': [
                {'name': n, 'rows': r, 'K': k, 'bits': b, 'groups': g, 'tail_codes': p,
                 'code_bytes': c, 'scale_bytes': s, 'pad_bytes': pb}
                for n, r, k, b, g, p, c, s, pb in rowsout],
            'note': 'Tail padding is width-independent in code COUNT but not in bytes; '
                    'bytes_tail = rows*pad*bits/8 rounds within a group block, which is exact '
                    'because rows*pad*bits is a multiple of 8 for all observed shapes.',
        }, fh, indent=1)
    print('\nwrote PEBBLE25_MIXED_GROUP64_CONTRACT.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

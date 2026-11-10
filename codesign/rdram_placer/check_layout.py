#!/usr/bin/env python3
"""Conservative layout-v2 allocation checks; not a deployment certification."""
import argparse
import itertools
import json
import sys
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

ROOT = Path(__file__).resolve().parents[2]
SCHEMAS = ROOT / 'codesign/schemas'
sys.path.insert(0, str(ROOT / 'scripts'))
from emit_deployment_layout_v1 import validate_layout as validate_v1


def schema_validator():
    registry = Registry()
    for path in SCHEMAS.glob('*.schema.json'):
        obj = json.loads(path.read_text())
        registry = registry.with_resource('https://tensor64.local/schemas/' + path.name,
                                          Resource.from_contents(obj))
    schema = json.loads((SCHEMAS / 'deployment_layout_v2.schema.json').read_text())
    return Draft202012Validator(schema, registry=registry)


def check(layout):
    errors = []
    def bad(code, detail):
        errors.append({'code': code, 'detail': detail})
    schema_errors = list(schema_validator().iter_errors(layout))
    if schema_errors:
        return {'verdict': 'NOT_RUN', 'errors': [{'code': 'E_SCHEMA', 'detail': e.message} for e in schema_errors]}
    if layout['schema_version'] != 'deployment-layout-v2':
        try:
            validate_v1(layout)
        except ValueError as e:
            bad('E_LEGACY', str(e))
        return {'verdict': 'FAIL' if errors else 'PASS_LEGACY_ONLY', 'errors': errors}
    phases = set(layout['phases'])
    tiers = {t['id']: t for t in layout['tiers']}
    regions = {r['id']: r for r in layout['regions']}
    if len(tiers) != len(layout['tiers']) or set(tiers) != {'rdram', 'rsp_dmem', 'rsp_imem', 'cart_rom', 'sd'}:
        bad('E_REFERENCE', 'tier IDs must be unique and cover all five tiers')
    if len(regions) != len(layout['regions']):
        bad('E_REFERENCE', 'duplicate region ID')
    def live(r):
        return phases if r['lifetime']['kind'] == 'static' else set(r['lifetime']['phases'])
    def offset(r):
        n = r['offset_bytes']
        if r['tier'] == 'rdram' and 0x80000000 <= n < 0xc0000000:
            return n & 0x1fffffff
        return n
    for r in layout['regions']:
        tier = tiers.get(r['tier'])
        if tier is None:
            bad('E_REFERENCE', r['id'] + ': missing tier'); continue
        pos, size = offset(r), r['reserved_bytes']
        if r['size_bytes'] > size:
            bad('E_REGION_SIZE', r['id'])
        if pos % r['alignment_bytes'] or pos % tier['alignment_bytes']:
            bad('E_ALIGNMENT', r['id'])
        if pos + size > tier['capacity_bytes']:
            bad('E_TIER_BOUNDS', r['id'])
        if not live(r) <= phases:
            bad('E_LIFETIME', r['id'])
        if r['tier'] in ('cart_rom', 'sd') and r['lifetime']['kind'] != 'static':
            bad('E_LIFETIME', r['id'] + ': persistent storage')
        for x in tier['excluded_ranges']:
            if pos < x['offset_bytes'] + x['size_bytes'] and x['offset_bytes'] < pos + size:
                bad('E_EXCLUDED', r['id'] + ':' + x['id'])
    for a, b in itertools.combinations(layout['regions'], 2):
        if a['tier'] == b['tier'] and live(a) & live(b) and offset(a) < offset(b) + b['reserved_bytes'] and offset(b) < offset(a) + a['reserved_bytes']:
            bad('E_LIVE_OVERLAP', a['id'] + ':' + b['id'])
    totals = {}
    for name, tier in tiers.items():
        rs = [r for r in layout['regions'] if r['tier'] == name]
        by_phase = {p: sum(r['reserved_bytes'] for r in rs if p in live(r)) for p in sorted(phases)}
        peak = max(by_phase.values(), default=0)
        end = max((offset(r) + r['reserved_bytes'] for r in rs), default=0)
        totals[name] = {'peak_bytes': peak, 'extent_bytes': end, 'peak_phases': [p for p, n in by_phase.items() if n == peak]}
        if peak > tier['capacity_bytes']:
            bad('E_TIER_BOUNDS', name + ': live bytes')
        if name == 'rdram' and max(peak, end) > layout['rdram_policy']['limit_bytes']:
            bad('E_RDRAM_POLICY', 'peak or extent exceeds policy')
    m = layout['model']; v, rank = m['vocab_size'], m['head_rank']
    minima = {'logits_f32': 4*v, 'q6_i32': 4*v, 'rsp_raw_i32': max(65536,4*v), 'rsp_guards': 128, 'factor_intermediates': 8*rank}
    for kind, minimum in minima.items():
        bindings = [o for o in layout['outputs'] if o['kind'] == kind]
        if len(bindings) != 1 or bindings[0]['region_id'] not in regions:
            bad('E_REFERENCE', 'output ' + kind); continue
        r = regions[bindings[0]['region_id']]
        if r['tier'] != 'rdram' or r['size_bytes'] < minimum:
            bad('E_OUTPUT_SIZE', kind)
    for t in layout['transfers']:
        src, dst = regions.get(t['source_region']), regions.get(t['destination_region'])
        if not src or not dst:
            bad('E_REFERENCE', 'transfer ' + t['id']); continue
        tp = set(t['live_phases'])
        if not tp <= phases or not tp <= live(src) or not tp <= live(dst):
            bad('E_LIFETIME', 'transfer ' + t['id'])
        n, stride = t['chunk_bytes'], t['slot_stride_bytes']
        needed = (t['slot_count']-1)*stride+n
        if n > stride or needed > min(dst['size_bytes'], dst['reserved_bytes']):
            bad('E_DMA_SLOT', t['id'])
        alignment = {'PI': 2, 'SP': 8, 'SD': 512}[t['engine']]
        if offset(src) % alignment or offset(dst) % (8 if t['engine'] == 'SD' else alignment) or n % alignment or stride % alignment:
            bad('E_DMA_ALIGNMENT', t['id'])
        allowed = {'PI': {('cart_rom','rdram')}, 'SD': {('sd','rdram')}, 'SP': {('rdram','rsp_dmem'),('rdram','rsp_imem'),('rsp_dmem','rdram')}}
        if (src['tier'], dst['tier']) not in allowed[t['engine']]:
            bad('E_DMA_TIER', t['id'])
        source_need = n if t['engine'] == 'SP' else t['transfer_bytes']
        if source_need > src['size_bytes']:
            bad('E_DMA_SOURCE', t['id'])
    for audit in layout['icache']:
        lines = set()
        for f in audit['report']['functions'].values():
            start = int(f['addr'], 16)
            lines.update(range(start // 32, (start + f['size'] + 31) // 32))
        if len(lines) * 32 > 16384:
            bad('E_ICACHE_HOTSET', audit['phase'])
    return {'verdict': 'FAIL' if errors else 'PASS_PARTIAL', 'errors': errors, 'tiers': totals,
            'coverage': 'partial: allocation and selected DMA/output/cache checks; not deployment certification'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('layout', type=Path)
    args = parser.parse_args()
    obj = json.loads(args.layout.read_text())
    result = check(obj.get('layout', obj))
    print(json.dumps(result, indent=2))
    return 1 if result['verdict'] in ('FAIL', 'NOT_RUN') else 0

if __name__ == '__main__':
    sys.exit(main())

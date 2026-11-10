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
from audit_icache_hotset import lines_of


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
    warnings = []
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
    for name in ('transfers', 'rsp_commands', 'stream_windows'):
        ids = [item['id'] for item in layout[name]]
        if len(ids) != len(set(ids)):
            bad('E_REFERENCE', 'duplicate ID in ' + name)
    transfers = {t['id']: t for t in layout['transfers']}
    sources = layout['sources']
    for entry in [*layout['tiers'], *layout['regions'], *layout['transfers'],
                  *layout['icache'], layout['dcache'], layout['pi_rate'], layout['rdram_policy'],
                  *(x for tier in layout['tiers'] for x in tier['excluded_ranges'])]:
        if entry['source_ref'] not in sources:
            bad('E_REFERENCE', 'missing source ' + entry['source_ref'])
    for layer in range(layout['model']['executed_layers']):
        if f'decode_layer_{layer}' not in phases:
            bad('E_REFERENCE', f'missing decode_layer_{layer}')
    if layout['coverage'] == 'source_bound':
        # Full build/asset/lifetime provenance checks are not implemented yet.
        bad('E_COVERAGE', 'source-bound coverage cannot yet be certified')
    if 'resource_manifest' in layout:
        rs = layout['resource_manifest']['resources']
        manifest = {r['id']: r for r in rs}
        if len(manifest) != len(rs):
            bad('E_REFERENCE', 'duplicate manifest resource ID')
        for tier in layout['tiers']:
            resource = manifest.get(tier['id'])
            if not resource:
                bad('E_REFERENCE', tier['id'] + ': missing manifest resource')
                continue
            constraints = resource.get('constraints', {})
            if ('capacity_bytes' in constraints and tier['capacity_bytes'] > constraints['capacity_bytes']):
                bad('E_TIER_BOUNDS', tier['id'] + ': exceeds manifest capacity')
            if ('alignment_bytes' in constraints and tier['alignment_bytes'] % constraints['alignment_bytes']):
                bad('E_ALIGNMENT', tier['id'] + ': manifest alignment')
    overlay = layout.get('layout_overlay', {}).get('bindings', [])
    bindings = {b['layout_id']: b for b in overlay}
    if len(bindings) != len(overlay):
        bad('E_REFERENCE', 'duplicate layout binding ID')
    for r in layout['regions']:
        for binding in r.get('layout_binding_ids', []):
            if binding not in bindings:
                bad('E_REFERENCE', r['id'] + ': missing layout binding ' + binding)
            elif bindings[binding]['byte_range']['length'] > r['size_bytes']:
                bad('E_REFERENCE', r['id'] + ': binding exceeds usable region')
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
        if (r['alignment_bytes'] & (r['alignment_bytes'] - 1) or
            tier['alignment_bytes'] & (tier['alignment_bytes'] - 1) or
            pos % r['alignment_bytes'] or pos % tier['alignment_bytes']):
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
        if offset(src) % alignment or offset(dst) % 8 or n % alignment or stride % alignment:
            bad('E_DMA_ALIGNMENT', t['id'])
        allowed = {'PI': {('cart_rom','rdram')}, 'SD': {('sd','rdram')}, 'SP': {('rdram','rsp_dmem'),('rdram','rsp_imem'),('rsp_dmem','rdram')}}
        if (src['tier'], dst['tier']) not in allowed[t['engine']]:
            bad('E_DMA_TIER', t['id'])
        # SP output recipes repeatedly drain a produced DMEM slot. SP inputs,
        # like PI/SD, read through the backing payload, including padded tail.
        source_need = (n if t['engine'] == 'SP' and src['tier'] == 'rsp_dmem' else
                       ((t['transfer_bytes'] + alignment - 1) // alignment) * alignment)
        if source_need > src['size_bytes']:
            bad('E_DMA_SOURCE', t['id'])
        if 'rate_ref' in t and (t['engine'] != 'PI' or t['rate_ref'] != layout['pi_rate']['id']):
            bad('E_REFERENCE', 'unknown rate for transfer ' + t['id'])
    for c in layout['rsp_commands']:
        active = set(c['live_phases'])
        if not active <= phases:
            bad('E_LIFETIME', 'command ' + c['id'])
        for rid, tier in [(c['imem_region'], 'rsp_imem'), *[(r, 'rsp_dmem') for r in c['dmem_regions']]]:
            region = regions.get(rid)
            if not region or region['tier'] != tier:
                bad('E_REFERENCE', c['id'] + ': invalid command region ' + rid)
            elif not active <= live(region):
                bad('E_DMA_LIFETIME', c['id'] + ': ' + rid)
        for tid in c['input_transfer_ids'] + c['output_transfer_ids']:
            t = transfers.get(tid)
            if not t or t['engine'] != 'SP':
                bad('E_REFERENCE', c['id'] + ': invalid SP transfer ' + tid)
            elif not active <= set(t['live_phases']):
                bad('E_DMA_LIFETIME', c['id'] + ': ' + tid)
        for tid in c['input_transfer_ids']:
            t = transfers.get(tid)
            if t and t['destination_region'] not in [c['imem_region'], *c['dmem_regions']]:
                bad('E_REFERENCE', c['id'] + ': input does not target owned RSP region ' + tid)
        for tid in c['output_transfer_ids']:
            t = transfers.get(tid)
            if t and t['source_region'] not in c['dmem_regions']:
                bad('E_REFERENCE', c['id'] + ': output does not originate in owned DMEM ' + tid)
        if not any(transfers.get(tid, {}).get('destination_region') == c['imem_region']
                   for tid in c['input_transfer_ids']):
            bad('E_REFERENCE', c['id'] + ': missing IMEM upload')
        imem = regions.get(c['imem_region'])
        if (imem and imem['tier'] == 'rsp_imem' and
            offset(imem) + imem['reserved_bytes'] <= tiers.get('rsp_imem', {}).get('capacity_bytes', 0) and
            not any(transfers.get(tid, {}).get('destination_region') == c['imem_region'] and
                            transfers[tid]['transfer_bytes'] >= imem['size_bytes']
                            for tid in c['input_transfer_ids'] if tid in transfers)):
            bad('E_DMA_SOURCE', c['id'] + ': IMEM upload does not cover image')
    for w in layout['stream_windows']:
        t = transfers.get(w['transfer_id'])
        if (not t or w['backing_region'] not in regions or w['staging_region'] not in regions or
            t['source_region'] != w['backing_region'] or t['destination_region'] != w['staging_region']):
            bad('E_REFERENCE', 'invalid stream window ' + w['id'])
    if 'kv_cache' in layout:
        k = layout['kv_cache']
        bound_regions = [b['region_id'] for b in layout['kv_regions']]
        if len(bound_regions) != len(set(bound_regions)):
            bad('E_KV_CACHE', 'KV roles cannot share an unpartitioned region')
        row = k['heads'] * (k['head_dim'] * k['code_bytes'] +
              ((k['head_dim'] + k['scale_group_elements'] - 1) // k['scale_group_elements']) * k['scale_bytes'])
        per = 2 * k['layers'] * row
        expected = {'rings': 2*k['layers'], 'bytes_per_ring_row': row, 'bytes_per_position': per,
                    'context_length': m['context_length'], 'committed_bytes': per*m['context_length'],
                    'staged_bytes': per*k['max_staged_steps'], 'undo_bytes': per*k['max_staged_steps']}
        if any(k[key] != value for key, value in expected.items()) or k['max_staged_steps'] > m['context_length']:
            bad('E_KV_CACHE', 'KV geometry mismatch')
        for kind in ('committed', 'staged', 'undo'):
            required = k[kind + '_bytes']
            bs = [b for b in layout['kv_regions'] if b['kind'] == kind]
            if len(bs) != (1 if required else 0):
                bad('E_KV_CACHE', kind + ': invalid bindings'); continue
            if not bs:
                continue
            r = regions.get(bs[0]['region_id'])
            if not r or r['tier'] != 'rdram' or r['size_bytes'] < required:
                bad('E_KV_CACHE', kind + ': missing or undersized region')
            elif kind == 'committed' and not {p for p in phases if p.startswith('decode_')} <= live(r):
                bad('E_KV_CACHE', 'committed KV does not persist through decode')
    expected_cache_phases = {p for p in phases if p.startswith('decode_')}
    cache_phases = [a['phase'] for a in layout['icache']]
    if set(cache_phases) != expected_cache_phases or len(cache_phases) != len(set(cache_phases)):
        bad('E_ICACHE_REPORT', 'decode audit phase coverage')
    for audit in layout['icache']:
        lines = set()
        report = audit['report']
        occ = {}
        for name, f in report['functions'].items():
            start = int(f['addr'], 16)
            lines.update(range(start // 32, (start + f['size'] + 31) // 32))
            for index in lines_of(start, f['size']):
                occ.setdefault(index, []).append(name)
        if len(lines) * 32 > 16384:
            bad('E_ICACHE_HOTSET', audit['phase'])
        pairs = {}
        for names in occ.values():
            for a, b in itertools.combinations(sorted(names), 2):
                pairs[a, b] = pairs.get((a, b), 0) + 1
        stated = {(c['a'], c['b']): c['shared_lines'] for c in report['conflicts']}
        edge = [c for c in report['conflicts'] if c['call_edge']]
        for conflict in edge:
            warnings.append({'code': 'W_ICACHE_CALL_EDGE', 'phase': audit['phase'],
                             'a': conflict['a'], 'b': conflict['b'],
                             'shared_lines': conflict['shared_lines'],
                             'note': 'static index pressure; not a measured slowdown'})
        if (report['missing_roots'] or report['hot_functions'] != len(report['functions']) or
            report['hot_bytes'] != sum(f['size'] for f in report['functions'].values()) or
            report['distinct_lines'] != len(occ) or report['footprint_bytes'] != len(occ)*32 or
            report['footprint_fraction'] != round(len(occ)*32/16384, 3) or
            report['lines_with_conflict'] != sum(len(names) > 1 for names in occ.values()) or
            len(stated) != len(report['conflicts']) or stated != pairs or
            report['call_edge_conflicts'] != edge):
            bad('E_ICACHE_REPORT', audit['phase'] + ': inconsistent audit or missing roots')
    return {'verdict': 'FAIL' if errors else 'PASS_PARTIAL', 'errors': errors, 'warnings': warnings, 'tiers': totals,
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

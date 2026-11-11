#!/usr/bin/env python3
"""Generate explicitly non-deployable layout-v2 placement previews.

All RDRAM/cart regions must participate in the solve. Other tiers, transfer
plans and evidence are supplied by the template and are not synthesized.
"""
import argparse
import copy
import json
import re
from pathlib import Path

from check_layout import check
from optimize import solve

ID = re.compile(r'^[a-z][a-z0-9_]{0,63}$')
RDRAM_BASE = 0x80000000


def generate(spec, template):
    if template.get('schema_version') != 'deployment-layout-v2':
        raise ValueError('v2 template required')
    initial = check(template)
    if initial['verdict'] != 'PASS_PARTIAL':
        raise ValueError('template fails partial checker: ' + str(initial['errors']))
    if template['coverage'] != 'accounting_fixture':
        raise ValueError('only accounting fixtures may be previewed')
    phases = set(template['phases'])
    if set(spec['phases']) != phases:
        raise ValueError('optimizer phases differ from template')
    movable = {r['id']: r for r in template['regions'] if r['tier'] in ('rdram', 'cart_rom')}
    objects = {o['id']: o for o in spec['objects']}
    if len(objects) != len(spec['objects']) or set(objects) != set(movable):
        raise ValueError('spec must include every RDRAM/cart allocation exactly once')
    tiers = {tier['id']: tier for tier in template['tiers']}
    if (spec['capacities']['rdram'] > template['rdram_policy']['limit_bytes'] or
        spec['capacities']['cart_rom'] > tiers['cart_rom']['capacity_bytes']):
        raise ValueError('solver capacities exceed template policy or tier')
    for rid, r in movable.items():
        o = objects[rid]
        if not ID.fullmatch(rid):
            raise ValueError('unsafe region ID')
        live = phases if r['lifetime']['kind'] == 'static' else set(r['lifetime']['phases'])
        if (o['size_bytes'] != r['reserved_bytes'] or
            o['alignment_bytes'] % r['alignment_bytes'] or set(o['live_phases']) != live):
            raise ValueError(rid + ': reservation, alignment or lifetime mismatch')
    # The template's reserved cart/RDRAM holes must be solver constraints,
    # not merely a post-solve checker failure. Never allow a spec override to
    # silently weaken these physical reservations.
    declared = [dict(tier=t['id'], **r) for t in template['tiers']
                if t['id'] in ('rdram', 'cart_rom') for r in t['excluded_ranges']]
    if 'excluded_ranges' in spec and spec['excluded_ranges'] != declared:
        raise ValueError('solver excluded ranges differ from template')
    # A preview can solve a smaller tier than the template's full physical
    # address space. Windows beyond its upper bound impose no constraints;
    # truncate any crossing that bound rather than rejecting a safe prefix.
    excluded = [{**r, 'size_bytes': min(r['size_bytes'],
                                        spec['capacities'][r['tier']] - r['offset_bytes'])}
                for r in declared if r['offset_bytes'] < spec['capacities'][r['tier']]]
    solved = solve({**spec, 'excluded_ranges': excluded})
    updated = copy.deepcopy(template)
    updated['label'] += ' (EXPERIMENTAL PREVIEW)'
    updated['limitations'].append('Unverified solver preview: not deployable; runtime relocation and scheduling are not established.')
    by_id = {r['id']: r for r in updated['regions']}
    for placement in solved['placements']:
        region = by_id[placement['id']]
        region['tier'] = placement['tier']
        region['offset_bytes'] = placement['offset_bytes']
    verdict = check(updated)
    if verdict['verdict'] != 'PASS_PARTIAL':
        raise ValueError('solved layout fails partial checker: ' + str(verdict['errors']))
    # Preview artifacts intentionally cannot be linked or included. The checker
    # is partial and an accounting fixture is never source-bound evidence.
    ld = ['/* EXPERIMENTAL PREVIEW: not deployable. Absolute symbols only. */',
          'ASSERT(0, "UNVERIFIED T64 PLACEMENT PREVIEW");']
    header = ['#ifndef T64_RDRAM_PREVIEW_H', '#define T64_RDRAM_PREVIEW_H',
              '#error "UNVERIFIED T64 PLACEMENT PREVIEW: do not deploy"']
    for r in sorted(updated['regions'], key=lambda x: x['id']):
        if r['tier'] != 'rdram':
            continue
        if not ID.fullmatch(r['id']):
            raise ValueError('unsafe region ID')
        off = r['offset_bytes']
        if 0x80000000 <= off < 0xc0000000:
            off &= 0x1fffffff
        addr = RDRAM_BASE + off
        ld.append(f"PROVIDE(__t64_{r['id']} = 0x{addr:08x});")
        header.append(f"#define T64_{r['id'].upper()}_ADDR 0x{addr:08x}u")
        header.append(f"#define T64_{r['id'].upper()}_BYTES {r['reserved_bytes']}u")
    header.append('#endif')
    return {'layout': updated, 'solver': solved, 'checker': verdict,
            'linker_fragment': '\n'.join(ld) + '\n', 'arena_header': '\n'.join(header) + '\n'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec', type=Path, required=True)
    p.add_argument('--template', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True, help='new output directory; never overwrites')
    args = p.parse_args()
    obj = json.loads(args.template.read_text())
    result = generate(json.loads(args.spec.read_text()), obj.get('layout', obj))
    args.out.mkdir(parents=True, exist_ok=False)
    for name, value in [('layout_v2.json', json.dumps(result['layout'], indent=2) + '\n'),
                        ('solve.json', json.dumps(result['solver'], indent=2) + '\n'),
                        ('check.json', json.dumps(result['checker'], indent=2) + '\n'),
                        ('rdram_preview.ld', result['linker_fragment']),
                        ('rdram_preview.h', result['arena_header'])]:
        with (args.out / name).open('x') as f:
            f.write(value)

if __name__ == '__main__': main()

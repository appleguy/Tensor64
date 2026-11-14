#!/usr/bin/env python3
"""Byte-exact inventory of the pinned G3 image. Does not certify deployment.

The ROM is partitioned into manifest assets and every intervening byte; unnamed
ranges are deliberately NOT asserted to be padding or reclaimable. The SD
bank is independent storage, not implicitly addressable cartridge SDRAM.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'codesign/rdram_placer'))
from optimize import solve, InfeasiblePlacement

LIMIT = 64 * 1024 * 1024
EXPECTED_MANIFEST = '19f5da2d09c0db3509cba2721fa539a211346eb94fa9539238d4b38d5aba8473'
EXPECTED_EXPORT = '60c43f558e530c8225d40c7c767794c90e1a2039f37625c2afcf2aa77fe918fb'
EXPECTED_ROM = 'e79a90fa75117f90fdcfcf665823a8acdb2d0304f94cfcd8b67629bcaabacf55'
BASE = Path('/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate(sections, required, size, limit=LIMIT):
    """Validate exact interval partition, not just sum (which hides overlap)."""
    ids = [s['id'] for s in sections]
    if len(ids) != len(set(ids)) or set(ids) != set(required):
        raise ValueError('omitted, duplicate or unexpected section')
    cursor = 0
    for s in sorted(sections, key=lambda x: x['offset']):
        o, n, a = s['offset'], s['size'], s['alignment']
        if not isinstance(a, int) or a <= 0 or a & (a - 1) or o % a:
            raise ValueError('alignment: ' + s['id'])
        if n <= 0 or o != cursor:
            raise ValueError('overlap or gap: ' + s['id'])
        cursor = o + n
        if cursor > limit:
            raise ValueError('flat cartridge overflow: ' + s['id'])
    if cursor != size or size > limit:
        raise ValueError('image size mismatch or overflow')


def inventory(rom, manifest):
    image = rom.read_bytes()
    manifest_bytes = manifest.read_bytes()
    if digest(manifest_bytes) != EXPECTED_MANIFEST:
        raise ValueError('wrong or incomplete build manifest')
    m = json.loads(manifest_bytes)
    if digest(image) != EXPECTED_ROM or m['rom_sha256'] != EXPECTED_ROM:
        raise ValueError('wrong ROM or manifest')
    assets = sorted(m['asset_layout'].items(), key=lambda x: x[1]['rom_offset'])
    sections = []
    pos = 0
    def add(name, off, length, align, kind):
        sections.append(dict(id=name, offset=off, size=length, alignment=align,
                             sha256=digest(image[off:off+length]), provenance=kind))
    for name, a in assets:
        off, length = a['rom_offset'], a['bytes']
        if off < pos or off + length > len(image):
            raise ValueError('invalid asset extent: ' + name)
        if off > pos:
            add('unclassified_%08x' % pos, pos, off-pos, 1,
                'actual ROM bytes: code, filesystem metadata and/or padding; not reclaimable')
        add(name, off, length, 32, 'actual manifest ROM extent; hash of bytes in ROM')
        pos = off + length
    if pos < len(image):
        add('unclassified_%08x' % pos, pos, len(image)-pos, 1,
            'actual ROM tail, not assumed reclaimable')
    required = [x['id'] for x in sections]
    validate(sections, required, len(image))
    # Existing deterministic solver validates the fixed physical asset addresses.
    # Complement ranges are checked by the exact partition above.
    objects = [dict(id=s['id'], size_bytes=s['size'], alignment_bytes=s['alignment'],
                    live_phases=['decode'], bytes_per_token=0, requests_per_token=0,
                    fixed_tier='cart_rom', fixed_offset=s['offset'], access_evidence='STATIC')
               for s in sections if s['provenance'].startswith('actual manifest')]
    layout = solve(dict(phases=['decode'], capacities=dict(rdram=7597480, cart_rom=LIMIT), objects=objects))
    export_bytes = (BASE / 'exp-e1/manifest.json').read_bytes()
    if digest(export_bytes) != EXPECTED_EXPORT:
        raise ValueError('wrong export manifest')
    export = json.loads(export_bytes)
    bank = export['files']['sol11_bank.bin']
    candidates = []
    for vocab in (24576, 32768):
        # Relaxed bound: no runtime, filesystem, tokenizer, padding or SD bank.
        # Restore core_4 to its unpadded trained-export size before summing.
        # Other model tensors are assumed to retain their 16k shapes; this is
        # a counterfactual architecture, not an exported/trained checkpoint.
        sizes = {name: a['bytes'] for name, a in assets}
        sizes['x5v6_core_4.bin'] = export['files']['x5v6_core_4.bin']['bytes']
        sizes['g3_rows.bin'] = vocab * 272
        sizes['z3_head.bin'] = 33024 + vocab * 129 // 2
        objs = [dict(id=name, size_bytes=n, alignment_bytes=1,
                     live_phases=['decode'], bytes_per_token=0, requests_per_token=0,
                     fixed_tier='cart_rom', access_evidence='ESTIMATED')
                for name, n in sizes.items()]
        if sum(sizes.values()) > LIMIT:
            status = 'INFEASIBLE_SUM_BOUND'
        else:
            try:
                status = solve(dict(phases=['decode'], capacities=dict(rdram=7597480, cart_rom=LIMIT), objects=objs))['status']
            except InfeasiblePlacement:
                status = 'INFEASIBLE'
        candidates.append(dict(vocab=vocab, section_sizes=sizes,
            minimum_asset_bytes=sum(sizes.values()), excess_bytes=max(0, sum(sizes.values())-LIMIT),
            solver_status=status,
            provenance='shape-only rows/head; other 16k manifest assets with core4 export size, no alignment',
            omitted_from_lower_bound=['runtime/code', 'filesystem/metadata', 'tokenizer/control', 'padding', 'SD bank'],
            interpretation='conditional negative bound for these unchanged non-vocab tensor shapes, not an actual ROM'))
    return dict(schema='t64-whole-image-inventory-v1', rom_sha256=EXPECTED_ROM,
                rom_bytes=len(image), limit_bytes=LIMIT, cart_base_address='0x10000000',
                manifest=str(manifest), manifest_sha256=EXPECTED_MANIFEST, export_manifest_sha256=EXPECTED_EXPORT,
                sections=sections, required_sections=required,
                fixed_asset_solver_status=layout['status'], candidate_relaxed_lower_bounds=candidates,
                external_sd_bank=dict(**bank, path=str(BASE / 'exp-e1/sol11_bank.bin'),
                    provenance='trained export manifest; separate SD extent, not mapped into flat ROM'),
                measured_rdram_highwater_bytes=7579584,
                rdram_note='sampled high-water only; not a static peak, stack or lifetime proof',
                limitations=['ROM non-asset intervals not individually classified',
                  'G3 physical ROM has pretokenized prompts; tokenizer assets/runtime not in this image',
                  '24k/32k trained weights and exported ROMs do not exist',
                  'candidate whole-image and strict/hard RDRAM lifetime placement not yet implemented'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', type=Path, default=BASE / 'build-phys/g5l2')
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    obj = inventory(a.build / 'x5v6_g5l2.z64', a.build / 'manifest.json')
    data = json.dumps(obj, indent=2) + '\n'
    if a.out:
        a.out.write_text(data)
    else:
        print(data, end='')


if __name__ == '__main__':
    main()

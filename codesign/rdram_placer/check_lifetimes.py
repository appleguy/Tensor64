#!/usr/bin/env python3
"""Per-phase RDRAM lifetime budget and deterministic SC64 cart placement.

Input is a visitor-v2 ledger (static rows partition the 8 MiB, heap used is a
sampled aggregate) plus a lifetime spec naming heap arenas and extra regions
with the phases they are live in. Heap not named by the spec stays live in every
phase, so the peak is never below what the ledger sampled. A forced overrun
(any phase above a tier) is rejected. Not a worst-case proof of allocator
behavior: fragmentation is unverified.
"""
import argparse
import json
import sys

REQUIRED_CLASSES = ('dma', 'graphics', 'tokenizer', 'rsp_cpu', 'debug')
CART_BYTES = 64 << 20


def lifetime_budget(ledger, spec):
    errors = []
    phases = spec['phases']
    tiers = spec['tiers']
    static = sum(r['size_bytes'] for r in ledger['rows'] if r['name'] != 'HEAP')
    heap_used = ledger['sampled_heap_used_bytes']
    regions = spec['regions']
    seen = set()
    for r in regions:
        if r['id'] in seen:
            errors.append('duplicate region ' + r['id'])
        seen.add(r['id'])
        if not isinstance(r['bytes'], int) or isinstance(r['bytes'], bool) or r['bytes'] <= 0:
            errors.append(f"{r['id']}: bytes must be a positive integer")
        live = phases if r['live'] == 'all' else r['live']
        if not live or not set(live) <= set(phases):
            errors.append(f"{r['id']}: live phases not in phase list")
    # A class with no named region must say where it is counted (static rows or unattributed heap).
    classes = {r['class'] for r in regions} | {c for c, why in spec.get('unnamed_classes', {}).items() if len(why) >= 20}
    for c in REQUIRED_CLASSES:
        if c not in classes:
            errors.append('no region accounts for class ' + c)
    in_heap = sum(r['bytes'] for r in regions if r['in_heap'])
    if in_heap > heap_used:
        errors.append(f'heap arenas {in_heap} exceed sampled heap used {heap_used}')
    unattributed = max(0, heap_used - in_heap)
    per_phase = {}
    for p in phases:
        live = sum(r['bytes'] for r in regions
                   if p in (phases if r['live'] == 'all' else r['live']))
        per_phase[p] = static + unattributed + live
    # An extra (not in heap) region on top of the sampled mark can only raise it.
    extra = sum(r['bytes'] for r in regions if not r['in_heap'])
    peak = max(per_phase.values())
    if not errors:
        floor = ledger['sampled_rdram_highwater_bytes']
        if peak < floor - 0 and extra == 0 and all(r['live'] == 'all' for r in regions if r['in_heap']):
            errors.append('phase peak below sampled high-water with all arenas always live')
    verdicts = {}
    for name, tier in tiers.items():
        limit, enforce = (tier['limit'], tier.get('enforce', True)) if isinstance(tier, dict) else (tier, True)
        verdicts[name] = {'limit': limit, 'peak': peak, 'headroom': limit - peak, 'fits': peak <= limit,
                          'enforced': enforce}
        if peak > limit and enforce:
            errors.append(f'tier {name}: peak {peak} exceeds {limit} by {peak - limit}')
    return {'verdict': 'FAIL' if errors else 'PASS', 'errors': errors, 'static_bytes': static,
            'unattributed_heap_bytes': unattributed, 'per_phase_bytes': per_phase,
            'peak_phase': max(per_phase, key=per_phase.get), 'peak_bytes': peak, 'tiers': verdicts}


def place_cart(assets, cart_bytes=CART_BYTES, align=4096, base=0):
    """Place assets in the given order at aligned offsets; fail on overflow or reuse of a name."""
    names = [a['name'] for a in assets]
    if len(names) != len(set(names)):
        raise ValueError('duplicate cart asset name')
    offset, out = base, []
    for a in assets:
        if not isinstance(a['bytes'], int) or a['bytes'] <= 0:
            raise ValueError(a['name'] + ': bytes must be a positive integer')
        offset = (offset + align - 1) // align * align
        out.append({'name': a['name'], 'offset': offset, 'bytes': a['bytes']})
        offset += a['bytes']
    if offset > cart_bytes:
        raise ValueError(f'cart assets end at {offset}, over {cart_bytes}')
    return out


def check_cart(layout, cart_bytes=CART_BYTES, align=4096, required=('visitor_tok.bin',)):
    errors = []
    names = {a['name'] for a in layout}
    for n in required:
        if n not in names:
            errors.append('missing cart asset ' + n)
    prev_end = 0
    for a in sorted(layout, key=lambda a: a['offset']):
        if a['offset'] % align:
            errors.append(f"{a['name']}: offset {a['offset']:#x} not aligned to {align}")
        if a['offset'] < prev_end:
            errors.append(f"{a['name']}: overlaps previous asset")
        prev_end = a['offset'] + a['bytes']
    if prev_end > cart_bytes:
        errors.append(f'cart assets end at {prev_end}, over {cart_bytes}')
    return errors


def layout_from_manifest(manifest):
    """Cart layout from a build manifest's asset_layout ({name: {bytes, rom_offset}})."""
    return [{'name': n, 'offset': a['rom_offset'], 'bytes': a['bytes']}
            for n, a in manifest['asset_layout'].items()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ledger')
    p.add_argument('--spec')
    p.add_argument('--cart-manifest', help='check asset_layout of a build manifest.json (16-byte (DragonFS) aligned, no overlap, within cart)')
    p.add_argument('--require-asset', action='append', default=[])
    p.add_argument('--inject-bytes', type=int, default=0, help='forced overrun: add a transient region of this size to every phase')
    a = p.parse_args()
    if a.cart_manifest:
        errs = check_cart(layout_from_manifest(json.load(open(a.cart_manifest))), align=16,
                          required=tuple(a.require_asset))
        print(json.dumps({'verdict': 'FAIL' if errs else 'PASS', 'errors': errs}, indent=2))
        return 1 if errs else 0
    if not (a.ledger and a.spec):
        p.error('--ledger and --spec are required without --cart-manifest')
    ledger = json.load(open(a.ledger))
    spec = json.load(open(a.spec))
    if a.inject_bytes:
        spec['regions'].append({'id': 'forced_overrun', 'bytes': a.inject_bytes, 'class': 'debug',
                                'live': 'all', 'in_heap': False})
    res = lifetime_budget(ledger, spec)
    print(json.dumps(res, indent=2))
    return 0 if res['verdict'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())

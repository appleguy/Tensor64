#!/usr/bin/env python3
"""Check a ledger partition without inventing locations for heap suballocations."""
import argparse
import json
from pathlib import Path

BASE, SIZE = 0x80000000, 8388608

def check_ledger(ledger):
    errors = []
    def bad(message): errors.append(message)
    rows = sorted(ledger['rows'], key=lambda r: r['start'])
    end = BASE
    for r in rows:
        if r['start'] != end:
            bad('gap or overlap before ' + r['name'])
        if r['end'] <= r['start'] or r['end'] - r['start'] != r['size_bytes']:
            bad('invalid interval ' + r['name'])
        if r['name'] == 'UNACCOUNTED':
            bad('unaccounted interval')
        end = r['end']
    if end != BASE + SIZE or ledger['total_bytes'] != SIZE:
        bad('not a complete Expansion Pak partition')
    heaps = [r for r in rows if r['name'] == 'HEAP']
    if len(heaps) != 1:
        bad('expected one aggregate HEAP')
    else:
        h = heaps[0]
        if (h['sampled_used_bytes'] < 0 or h['sampled_free_bytes'] < 0 or
            h['sampled_used_bytes'] > h['size_bytes'] or h['sampled_free_bytes'] > h['size_bytes']):
            bad('heap sample outside aggregate heap')
        if h['sampled_used_bytes'] + h['sampled_free_bytes'] != h['size_bytes']:
            bad('heap sample does not sum to heap size')
        if ledger['sampled_heap_used_bytes'] != h['sampled_used_bytes'] or ledger['sampled_heap_free_bytes'] != h['sampled_free_bytes']:
            bad('heap sample disagrees with aggregate')
        if ('sampled_rdram_highwater_bytes' in ledger and
            ledger['sampled_rdram_highwater_bytes'] != SIZE - h['sampled_free_bytes']):
            bad('sampled RDRAM high-water disagrees with aggregate heap sample')
    if ledger.get('unaccounted_bytes') != 0:
        bad('unaccounted total is nonzero')
    if ledger.get('ledger_version') == 'visitor-v2':
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] /
                               'benchmarks/n64/g3_champ16k_runtime_v1'))
        from rdram_ledger import classify_visitor
        for key in ('tokenizer_sha256', 'id_map_sha256', 'base_rom_sha256',
                    'elf_sha256', 'rom_sha256'):
            if not isinstance(ledger.get(key), str) or len(ledger[key]) != 64:
                bad('missing source build identity: '+key)
        allowed = {'1', '2', '3', 'MOVE:cart-sdram', 'MOVE:flash',
                   'MOVE:drop-in-production', 'MOVE:review', 'MOVE:split-heap'}
        names = {r['name'] for r in rows}
        tables = {'.rodata.demo_merges', '.rodata.demo_byte_ids',
                  '.rodata.demo_token_offsets', '.rodata.demo_token_pool'}
        cart = ledger.get('tokenizer_cart_asset')
        location = ledger.get('tokenizer_location')
        if location == 'cart_sdram':
            if (not isinstance(cart, dict) or type(cart.get('bytes')) is not int
                or cart['bytes'] <= 0 or type(cart.get('rom_offset')) is not int
                or cart['rom_offset'] < 0 or
                names & tables):
                bad('cart tokenizer missing, invalid or duplicated in RDRAM')
            scope = ledger.get('candidate_layout_scope')
            if scope is not None:
                slot = scope.get('slot') if isinstance(scope, dict) else None
                if (not isinstance(slot, dict) or scope.get('evidence_class') != 'HOST_FIXTURE_ONLY'
                        or not isinstance(cart, dict)
                        or any(type(region.get(k)) is not int
                               for region in (slot, cart) for k in ('rom_offset', 'bytes'))
                        or not 0 <= slot['rom_offset'] <= cart['rom_offset']
                        or slot['rom_offset'] % 16 or cart['rom_offset'] % 16
                        or not 0 < cart['bytes'] <= slot['rom_offset'] + slot['bytes'] - cart['rom_offset']):
                    bad('candidate tokenizer exceeds aligned fixture slot')
        elif location == 'rdram':
            if cart is not None or not tables <= names:
                bad('legacy tokenizer tables missing or cart asset unexpectedly present')
        else:
            bad('unknown tokenizer location')
        for r in rows:
            tag = r.get('criterion')
            reason = r.get('criterion_reason', '')
            touches = r.get('touches_per_token', '')
            if tag not in allowed:
                bad('unjustified RDRAM row: '+r['name'])
            try:
                expected_tag, expected_reason, expected_touches = classify_visitor(r)
                if tag != expected_tag or not reason.startswith(expected_reason) or touches != expected_touches:
                    bad('unjustified RDRAM criterion/evidence: '+r['name'])
            except (ValueError, KeyError, TypeError) as exc:
                bad('unclassifiable linked row: '+r.get('name','?')+': '+str(exc))
            if not isinstance(reason, str) or len(reason.strip()) < 25:
                bad('missing specific residency rationale: '+r['name'])
            if not isinstance(touches, str) or not touches.startswith('source-derived: '):
                bad('missing source-scoped access evidence: '+r['name'])
            if tag in ('1','2') and ('per-symbol' in reason or 'unknown' in reason):
                bad('unproven hot/buffer residency: '+r['name'])
            if r['name'] == 'HEAP' and tag != 'MOVE:split-heap':
                bad('aggregate heap is not an individually justified DMA buffer')
            if r['name'] == 'stack reserve' and tag != '3':
                bad('CPU/interrupt stack must remain architecturally allocated')
        actionable = sum(r['size_bytes'] for r in rows if r.get('criterion')
                         in ('MOVE:cart-sdram', 'MOVE:drop-in-production'))
        review = sum(r['size_bytes'] for r in rows if r.get('criterion') == 'MOVE:review')
        if ledger.get('move_candidate_bytes') != actionable:
            bad('actionable MOVE count disagrees with rows')
        if ledger.get('review_required_bytes') != review:
            bad('unproven residency review count disagrees with rows')
        stack = next((r for r in rows if r['name'] == 'stack reserve'), None)
        evidence = ledger.get('stack_measurement')
        if evidence is not None:
            if (not isinstance(evidence, dict) or
                evidence.get('evidence_class') != 'MEASURED-PHYS' or
                not isinstance(evidence.get('matched_elf'), bool) or
                not isinstance(evidence.get('observed_bytes'), int) or
                not 0 < evidence['observed_bytes'] <= 65536 or
                not stack or stack.get('measured_highwater_bytes') != evidence['observed_bytes'] or
                not evidence.get('elf_sha256') or not evidence.get('rom_sha256') or
                not evidence.get('capture') or
                not isinstance(evidence.get('binary_sha_verified'), bool) and
                    evidence.get('matched_elf') is False or
                (evidence['matched_elf'] and
                 (evidence['elf_sha256'] != ledger.get('elf_sha256') or
                  evidence['rom_sha256'] != ledger.get('rom_sha256')))):
                bad('stack measurement lacks matching capture provenance')
        elif stack and stack.get('measured_highwater_bytes') is not None:
            bad('unproven stack high-water')
    verdict = 'FAIL' if errors else ('PASS_LEDGER_V2_LIMITED' if ledger.get('ledger_version') == 'visitor-v2' else 'PASS_PARTITION_ONLY')
    note = 'No heap arena addresses/lifetimes or deployment fit certified; source-derived review rows and post-startup stack paint are explicitly limited.'
    if 'candidate_layout_scope' in ledger:
        note += ' Candidate layout is a host fixture check, not a candidate ROM link or measurement.'
    return {'verdict': verdict, 'errors': errors, 'note': note}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('ledger', type=Path)
    args = p.parse_args()
    result = check_ledger(json.loads(args.ledger.read_text()))
    print(json.dumps(result, indent=2))
    return bool(result['errors'])

if __name__ == '__main__': raise SystemExit(main())

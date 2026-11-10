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
    return {'verdict': 'FAIL' if errors else 'PASS_PARTITION_ONLY', 'errors': errors,
            'note': 'HEAP is an aggregate; descriptors are not extra allocations; no arena addresses, liveness, policy fit, or residency certified.'}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('ledger', type=Path)
    args = p.parse_args()
    result = check_ledger(json.loads(args.ledger.read_text()))
    print(json.dumps(result, indent=2))
    return bool(result['errors'])

if __name__ == '__main__': raise SystemExit(main())

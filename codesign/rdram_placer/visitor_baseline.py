#!/usr/bin/env python3
"""Solve known visitor ranges and an explicitly hypothetical framebuffer position."""
import argparse
import hashlib
import json
from pathlib import Path

from check_ledger import BASE, SIZE, check_ledger
from optimize import POLICY, solve


def baseline(ledger, elf_sha256, capture_input, capture_result):
    """Bind a capture and reproduce known static prefix/stack addresses only."""
    if check_ledger(ledger)['verdict'] != 'PASS_PARTITION_ONLY':
        raise ValueError('ledger is not a complete partition')
    if ledger['elf_sha256'] != elf_sha256 or capture_input.get('elf') != elf_sha256:
        raise ValueError('ELF/ledger/capture identity mismatch')
    if not capture_result.get('passed') or capture_result.get('rom_sha256') != capture_input.get('rom'):
        raise ValueError('capture did not pass or ROM identity mismatch')
    for field in ('wall_ticks', 'ticks_per_sec', 'tokens'):
        value = capture_result.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError('invalid physical capture ' + field)
    if capture_result.get('rdram_highwater') != ledger['sampled_rdram_highwater_bytes']:
        raise ValueError('capture and ledger high-water disagree')
    rows = sorted(ledger['rows'], key=lambda r: r['start'])
    heap_index = next(i for i, r in enumerate(rows) if r['name'] == 'HEAP')
    heap = rows[heap_index]
    trailing = rows[heap_index + 1:]
    if not trailing or any(r['name'] not in ('heap guard', 'stack reserve') for r in trailing):
        raise ValueError('unknown allocations beyond aggregate heap')
    if sum(r['size_bytes'] for r in rows[:heap_index]) != heap['start'] - BASE:
        raise ValueError('linked prefix is not contiguous')
    def fixed(id, start, size):
        return dict(id=id, size_bytes=size, alignment_bytes=1, live_phases=['all'],
                    bytes_per_token=0, requests_per_token=0, access_evidence='STATIC',
                    pinned=True, fixed_tier='rdram', fixed_offset=start)
    objects = [fixed('linked_prefix', BASE, heap['start'] - BASE)]
    objects.extend(fixed('tail_' + str(i), r['start'], r['size_bytes']) for i, r in enumerate(trailing))
    recorded = heap['start'] - BASE + heap['sampled_used_bytes'] + sum(r['size_bytes'] for r in trailing)
    if recorded != capture_result['rdram_highwater']:
        raise ValueError('sampled high-water arithmetic disagrees')
    result = solve(dict(phases=['all'], capacities={'rdram': SIZE, 'cart_rom': 67108864},
                        rdram_policy_bytes=POLICY, objects=objects))
    expected = [heap['start'] - BASE] + [r['size_bytes'] for r in trailing]
    if [p['size_bytes'] for p in result['placements']] != expected:
        raise ValueError('fixed partition solve size mismatch')
    expected_offsets = [0] + [r['start'] - BASE for r in trailing]
    if [p['offset_bytes'] for p in result['placements']] != expected_offsets:
        raise ValueError('fixed partition solve address mismatch')
    descriptors = [a for a in ledger.get('heap_arena_descriptors', [])
                   if a.get('name') == 'framebuffer pixel plane']
    hypothetical = None
    if descriptors:
        if len(descriptors) != 1:
            raise ValueError('expected at most one framebuffer descriptor')
        fb = descriptors[0]
        size, align = fb.get('size_bytes'), fb.get('alignment_bytes')
        if (fb.get('address') is not None or fb.get('criterion') != '1' or
            isinstance(size, bool) or not isinstance(size, int) or size <= 0 or
            size > heap['sampled_used_bytes'] or align != 64):
            raise ValueError('invalid framebuffer descriptor')
        model = dict(id='framebuffer', size_bytes=size, alignment_bytes=align,
                     live_phases=['all'], bytes_per_token=0, requests_per_token=0,
                     access_evidence='STATIC', pinned=True, fixed_tier='rdram')
        placed = solve(dict(phases=['all'], capacities={'rdram': SIZE, 'cart_rom': 67108864},
                            rdram_policy_bytes=POLICY, objects=objects + [model]))
        hypothetical = next(p for p in placed['placements'] if p['id'] == 'framebuffer')
        if not heap['start'] - BASE <= hypothetical['offset_bytes'] < heap['end'] - BASE:
            raise ValueError('hypothetical framebuffer outside heap')
    return {'status': 'PARTIAL_STATIC_ADDRESSES_MATCH', 'elf_sha256': elf_sha256,
            'hypothetical_framebuffer_placement': hypothetical,
            'framebuffer_placement_note': 'Hypothetical only: other heap allocations and fragmentation are not modeled; no actual address or fit is established.',
            'known_fixed_placements': result['placements'], 'heap_used_bytes': heap['sampled_used_bytes'],
            'heap_free_bytes': heap['sampled_free_bytes'], 'heap_arenas': ledger.get('heap_arena_descriptors', []),
            'sampled_rdram_highwater_bytes': recorded,
            'physical_demo_inclusive_ms_per_token': capture_result['wall_ticks'] * 1000 / (capture_result['ticks_per_sec'] * capture_result['tokens']),
            'physical_wall_ticks': capture_result['wall_ticks'], 'physical_tokens': capture_result['tokens'],
            'predicted_ms_per_token': None,
            'warning': 'PARTIAL: linked prefix and tail only; aggregate heap is not placed. Capture wall is demo-inclusive, synthetic/untrained, and not a steady-state per-token measurement. No performance prediction or runtime-schedule proof.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ledger', type=Path, required=True)
    p.add_argument('--elf', type=Path, required=True)
    p.add_argument('--capture', type=Path, required=True)
    args = p.parse_args()
    ledger = json.loads(args.ledger.read_text())
    if Path(ledger['capture']).resolve() != args.capture.resolve():
        raise ValueError('capture path does not match ledger')
    result = baseline(ledger, hashlib.sha256(args.elf.read_bytes()).hexdigest(),
                      json.loads((args.capture / 'inputs.json').read_text()),
                      json.loads((args.capture / 'result.json').read_text()))
    print(json.dumps(result, indent=2))

if __name__ == '__main__': main()

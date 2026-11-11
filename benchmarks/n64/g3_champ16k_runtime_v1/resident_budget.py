#!/usr/bin/env python3
"""Reject resident allocations exceeding a source-bound sampled RDRAM budget.

A passing sample is only an optimistic upper bound, not a placement or a
worst-case safety proof. No proposed relocation is credited as freed memory.
"""
import argparse
import hashlib
import json
from pathlib import Path

POLICY_BYTES = 7_597_480


def budget(ledger, inputs, result, elf_sha256, candidate_bytes):
    visitor = 'elf' in inputs
    input_elf = inputs['elf'] if visitor else inputs['elf_sha256']
    if ledger['elf_sha256'] != elf_sha256 or input_elf != elf_sha256:
        raise ValueError('ELF identity mismatch')
    if result.get('passed') is not True or ledger['unaccounted_bytes'] != 0:
        raise ValueError('capture or ledger did not pass')
    if isinstance(candidate_bytes, bool) or not isinstance(candidate_bytes, int) or candidate_bytes <= 0:
        raise ValueError('candidate size must be a positive integer')
    high = ledger['sampled_rdram_highwater_bytes']
    if visitor and (result.get('rom_sha256') != inputs.get('rom') or
                    result.get('rdram_highwater') != high):
        raise ValueError('visitor capture identity or high-water mismatch')
    if isinstance(high, bool) or not isinstance(high, int) or not 0 < high <= ledger['total_bytes']:
        raise ValueError('invalid sampled high-water')
    available = max(0, POLICY_BYTES - high)
    return {'elf_sha256': elf_sha256, 'sampled_highwater_bytes': high,
            'policy_bytes': POLICY_BYTES, 'sampled_headroom_bytes': available,
            'candidate_bytes': candidate_bytes,
            'minimum_additional_bytes_to_free': max(0, high + candidate_bytes - POLICY_BYTES),
            'sample_can_fit': high + candidate_bytes <= POLICY_BYTES,
            'status': 'sample only; allocation overhead, fragmentation and worst-case peak are unverified'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ledger', type=Path, required=True)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--elf', type=Path, required=True)
    parser.add_argument('--candidate-bytes', type=int, required=True)
    args = parser.parse_args()
    ledger = json.loads(args.ledger.read_text())
    if Path(ledger['capture']).resolve() != args.capture.resolve():
        raise ValueError('capture identity mismatch')
    value = budget(ledger, json.loads((args.capture / 'inputs.json').read_text()),
                   json.loads((args.capture / 'result.json').read_text()),
                   hashlib.sha256(args.elf.read_bytes()).hexdigest(), args.candidate_bytes)
    print(json.dumps(value, indent=2))
    return 0 if value['sample_can_fit'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

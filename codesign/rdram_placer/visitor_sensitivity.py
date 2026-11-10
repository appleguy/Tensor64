#!/usr/bin/env python3
"""Counterfactual sensitivity, NOT a visitor placement or safe relocation plan."""
import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

from optimize import solve


def prepare(ledger, elf_hash, nm_text):
    if ledger['elf_sha256'] != elf_hash:
        raise ValueError('ELF hash differs from ledger')
    symbols = {}
    for line in nm_text.splitlines():
        fields = line.split()
        if len(fields) == 4 and fields[3] in ('state', 'model'):
            if fields[3] in symbols:
                raise ValueError('ambiguous static symbol ' + fields[3])
            addr, size = int(fields[0], 16), int(fields[1], 16)
            if not 0x80000000 <= addr < 0x80800000 or size <= 0:
                raise ValueError('invalid static symbol')
            symbols[fields[3]] = (addr - 0x80000000, size)
    if set(symbols) != {'state', 'model'}:
        raise ValueError('state/model symbol missing')
    ordered = sorted((offset, size, name) for name, (offset, size) in symbols.items())
    if ordered[0][0] + ordered[0][1] != ordered[1][0]:
        raise ValueError('static symbols are not adjacent; do not invent a partition')
    arenas = {r['name']: r for r in ledger['heap_arena_descriptors']}
    names = ('z3_head.bin', 'g3_router.bin')
    if any(name not in arenas or arenas[name]['address'] is not None for name in names):
        raise ValueError('expected unresolved visitor heap arenas')
    def fixed(name, offset, size):
        return dict(id=name, size_bytes=size, alignment_bytes=1, live_phases=['decode'],
                    bytes_per_token=0, requests_per_token=0, access_evidence='STATIC',
                    pinned=True, fixed_tier='rdram', fixed_offset=offset)
    prefix = [fixed('linked_prefix', 0, ordered[0][0])]
    prefix.extend(fixed(name, off, size) for off, size, name in ordered)
    end = ordered[-1][0] + ordered[-1][1]
    head_size = arenas[names[0]]['size_bytes']
    capacity = ((end + 63) // 64) * 64 + head_size
    if capacity > 7_597_480:
        raise ValueError('counterfactual budget exceeds policy')
    return prefix, arenas, capacity


def sweep(ledger, elf_hash, nm_text):
    fixed, arenas, capacity = prepare(ledger, elf_hash, nm_text)
    cases = []
    for head_touches, router_touches in ((1,1), (1,8), (8,1)):
        objects = list(fixed)
        for name, filename, touches in (('head', 'z3_head.bin', head_touches), ('router', 'g3_router.bin', router_touches)):
            size = arenas[filename]['size_bytes']
            objects.append(dict(id=name, size_bytes=size, alignment_bytes=64, live_phases=['decode'],
                                bytes_per_token=size*touches, requests_per_token=math.ceil(size/65536)*touches,
                                access_evidence='ESTIMATED'))
        result = solve(dict(phases=['decode'], capacities={'rdram':capacity, 'cart_rom':67108864}, objects=objects))
        cases.append(dict(head_estimated_full_reads=head_touches, router_estimated_full_reads=router_touches, result=result))
    return dict(elf_sha256=elf_hash, rdram_counterfactual_capacity=capacity, cases=cases,
                warning='NOT a visitor baseline: linked prefix through model plus two hypothetical heap assets only; no stack, guards, staging, other allocations, backing copies, feasibility, or overlap schedule. Full reads and requests are ESTIMATED.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ledger', type=Path, required=True)
    p.add_argument('--elf', type=Path, required=True)
    p.add_argument('--nm', required=True)
    args = p.parse_args()
    digest = hashlib.sha256(args.elf.read_bytes()).hexdigest()
    nm_text = subprocess.check_output([args.nm, '-S', str(args.elf)], text=True)
    print(json.dumps(sweep(json.loads(args.ledger.read_text()), digest, nm_text), indent=2))

if __name__ == '__main__': main()

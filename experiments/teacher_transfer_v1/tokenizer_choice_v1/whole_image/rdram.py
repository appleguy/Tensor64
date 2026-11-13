#!/usr/bin/env python3
"""Partition the pinned physical RDRAM capture using the existing map ledger.

Heap usage is a sampled aggregate, not individually placed or a peak guarantee.
"""
import hashlib
import json
import re
import struct
import sys
from pathlib import Path
from inventory import BASE, EXPECTED_ROM

ROOT = Path(__file__).resolve().parents[4]
RUNTIME = ROOT / 'benchmarks/n64/g3_champ16k_runtime_v1'
sys.path.insert(0, str(RUNTIME))
from rdram_ledger import BASE as RBASE, END, contributions, ledger

RDRAM_STRICT = 7597480
RDRAM_HARD = 8357228


def elf_sections(data):
    # GNU MIPS ELF32 big-endian, as produced by this pinned build.
    if data[:6] != b'\x7fELF\x01\x02':
        raise ValueError('expected big-endian ELF32')
    shoff = struct.unpack_from('>I', data, 32)[0]
    entsize, count, names = struct.unpack_from('>HHH', data, 46)
    if entsize < 40 or not count or names >= count or shoff + entsize*count > len(data):
        raise ValueError('invalid ELF section table')
    entries = [struct.unpack_from('>10I', data, shoff + entsize*i) for i in range(count)]
    n = entries[names]
    if n[4] + n[5] > len(data):
        raise ValueError('invalid section name table')
    strings = data[n[4]:n[4]+n[5]]
    out = []
    for e in entries:
        name, typ, flags, addr, off, size = e[:6]
        if flags & 2 and size:
            end = strings.find(b'\0', name)
            if name >= len(strings) or end < 0:
                raise ValueError('invalid section name')
            out.append((strings[name:end].decode('ascii'), addr, size))
    if not out:
        raise ValueError('no allocated sections')
    return out


def sha(data): return hashlib.sha256(data).hexdigest()


def capture(build, run):
    elf = (build/'build/obj/e2e_decoder_v1.elf').read_bytes()
    mp = (build/'build/obj/e2e_decoder_v1.map').read_bytes()
    inputs = json.loads((run/'inputs.json').read_text())
    result = json.loads((run/'result.json').read_text())
    if not result.get('passed') or inputs.get('elf_sha256') != sha(elf):
        raise ValueError('capture not bound to passing ELF')
    if inputs.get('rom_sha256') != EXPECTED_ROM:
        raise ValueError('capture not bound to pinned ROM')
    text = (run/'telemetry.txt').read_text()
    matches = re.findall(r'^T64BENCH,X5_FINAL,.*?rdram_highwater_bytes=(\d+),heap_peak_used_bytes=(\d+),heap_total_bytes=(\d+)', text, re.M)
    if len(matches) != 1: raise ValueError('ambiguous capture')
    high, used, total = map(int, matches[0])
    sec = elf_sections(elf)
    rows = ledger(sec, contributions(mp.decode(), sec), used, total)
    if high != END-RBASE-total+used:
        raise ValueError('capture high-water arithmetic mismatch')
    summary = {}
    for r in rows:
        k = r.get('section', r['name'])
        summary[k] = summary.get(k, 0) + r['size_bytes']
    return dict(elf_sha256=sha(elf), map_sha256=sha(mp), telemetry_sha256=sha(text.encode()),
        sampled_highwater_bytes=high, sampled_heap_used_bytes=used, heap_arena_bytes=total,
        physical_capacity_bytes=END-RBASE,
        strict_limit_bytes=RDRAM_STRICT, hard_limit_bytes=RDRAM_HARD,
        sampled_strict_margin_bytes=RDRAM_STRICT-high, sampled_hard_margin_bytes=RDRAM_HARD-high,
        allocated_elf_sections=[dict(name=n, address=a, bytes=z) for n,a,z in sec],
        partition_summary_bytes=summary, partition=rows,
        note='Full physical address partition, sampled heap aggregate; dynamic allocation coexistence and stack peak are unproved. Margins are sampled, not guarantees.')


if __name__ == '__main__':
    print(json.dumps(capture(BASE/'build-phys/g5l2', BASE/'resab-B1'), indent=2))

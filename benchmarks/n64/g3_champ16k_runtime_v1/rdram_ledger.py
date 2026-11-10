#!/usr/bin/env python3
"""Partition Expansion Pak RDRAM from a GNU link map, ELF and bound capture.

Heap allocations are NOT placed from aggregate mallinfo: the heap is one address
range, with used/free totals as attributes, not fabricated contiguous addresses.
"""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

BASE, END = 0x80000000, 0x80800000


def sections(text):
    out = []
    pattern = r'^\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([\da-fA-F]+)\s+[\da-fA-F]+\s+([\da-fA-F]+)\s+[\da-fA-F]+\s+(\S+)'
    for line in text.splitlines():
        m = re.match(pattern, line)
        if m and 'A' in m[4] and int(m[3], 16):
            out.append((m[1], int(m[2], 16), int(m[3], 16)))
    if not out:
        raise ValueError('no allocated ELF sections')
    return out


def contributions(text, allocated):
    """Parse input sections including GNU ld's wrapped input-section names."""
    head, text = text.split('Linker script and memory map', 1)
    line_offset = head.count('\n')
    rows, pending = [], None
    bounds = [(name, start, start + size) for name, start, size in allocated]
    item = re.compile(r'^\s+(\.\S+|\*fill\*)(?:\s+0x([\da-fA-F]+)\s+0x([\da-fA-F]+)\s*(.*))?$')
    continuation = re.compile(r'^\s+0x([\da-fA-F]+)\s+0x([\da-fA-F]+)\s*(.*)$')
    for lineno, line in enumerate(text.splitlines(), 1):
        m = item.match(line)
        if m:
            name, addr, size, src = m.groups()
            pending = name if addr is None else None
        elif pending and (m := continuation.match(line)):
            name = pending
            addr, size, src = m.groups()
            pending = None
        else:
            pending = None
            continue
        if addr is None:
            continue
        start, size = int(addr, 16), int(size, 16)
        if not size or not BASE <= start < END:
            continue
        match = [b for b in bounds if b[1] <= start and start + size <= b[2]]
        if not match:
            raise ValueError(f'map contribution outside ELF section: {line}')
        source = src.strip() if name != '*fill*' else 'linker fill'
        if name != '*fill*' and not source:
            raise ValueError(f'missing map source: {line}')
        rows.append(dict(name=name, section=match[0][0], start=start, end=start+size,
                         source=source, map_line=lineno+line_offset, production='unknown'))
    return rows


def ledger(allocated, parts, heap_used, heap_total):
    allocated = sorted(allocated, key=lambda s: s[1])
    rows = []
    def add(name, start, end, source, **extra):
        if end < start: raise ValueError('overlapping or inverted ranges')
        if end > start:
            rows.append(dict(name=name, start=start, end=end, size_bytes=end-start,
                             source=source, production='unknown', **extra))
    pos = BASE
    for section, start, size in allocated:
        if start < pos or start+size > END: raise ValueError('invalid ELF sections')
        add('reserved low memory' if pos == BASE else 'inter-section alignment', pos, start, 'ELF section boundaries')
        pos = start
        for p in sorted((p for p in parts if p['section'] == section), key=lambda p: p['start']):
            if p['start'] < pos: raise ValueError('overlapping map contributions')
            add('UNACCOUNTED', pos, p['start'], 'missing map contribution')
            add(p['name'], p['start'], p['end'], p['source'], section=section, map_line=p['map_line'])
            pos = p['end']
        add('UNACCOUNTED', pos, start+size, 'missing map contribution')
        pos = start+size
    heap_top = END - 65536 - 64
    if heap_total != heap_top-pos or not 0 <= heap_used <= heap_total:
        raise ValueError('capture heap total does not match ELF and guarded heap ABI')
    add('HEAP', pos, heap_top, 'libdragon heap ABI and sampled mallinfo',
        sampled_used_bytes=heap_used, sampled_free_bytes=heap_total-heap_used)
    add('heap guard', heap_top, heap_top+64, 'runtime_guard.h')
    add('stack reserve', heap_top+64, END, 'libdragon heap ABI', measured_highwater_bytes=None)
    if sum(r['size_bytes'] for r in rows) != END-BASE: raise ValueError('partition error')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('build', type=Path, help='g5l2 build directory')
    p.add_argument('--physical-run', type=Path, required=True)
    p.add_argument('--tool-prefix', default='mips64-elf-')
    a = p.parse_args()
    elf = a.build/'build/obj/e2e_decoder_v1.elf'
    mp = a.build/'build/obj/e2e_decoder_v1.map'
    inputs = json.loads((a.physical_run/'inputs.json').read_text())
    result = json.loads((a.physical_run/'result.json').read_text())
    sha = hashlib.sha256(elf.read_bytes()).hexdigest()
    if sha != inputs['elf_sha256'] or not result.get('passed'):
        raise ValueError('capture is not a passing run of this ELF')
    telemetry = (a.physical_run/'telemetry.txt').read_text()
    captures = re.findall(r'^T64BENCH,X5_FINAL,.*?rdram_highwater_bytes=(\d+),heap_peak_used_bytes=(\d+),heap_total_bytes=(\d+)', telemetry, re.M)
    if len(captures) != 1: raise ValueError('missing or ambiguous heap sample')
    high, used, total = map(int, captures[0])
    sec = sections(subprocess.check_output([a.tool_prefix+'readelf', '-W', '-S', str(elf)], text=True))
    parts = contributions(mp.read_text(), sec)
    manifest = json.loads((a.build/'manifest.json').read_text())
    geometry, assets = manifest['geometry'], manifest['asset_layout']
    runtime = manifest['g3_runtime']
    if not (runtime.get('runtime_guard') and runtime.get('trace_buffer_omitted')
            and runtime.get('trained_router_only') and manifest['context_tokens'] == 256):
        raise ValueError('unsupported runtime: expected guarded ctx256 trained-router-only sustained configuration')
    if geometry['ring_bytes'] != geometry['slots'] * geometry['slot_bytes']:
        raise ValueError('inconsistent ring geometry')
    arenas = [dict(name='PI ring slots', size_bytes=geometry['ring_bytes'], address=None,
                   source='x5v6_main.c: core_buffer = memalign; manifest geometry')]
    for name, source in [('x5_resident.bin', 'x5v6_main.c: load_asset resident'),
                         ('z3_head.bin', 'guest_binding.h: g3_setup'),
                         ('g3_router.bin', 'guest_binding.h: g3_setup'),
                         ('engram_kv_fused.bin', 'x5v6_main.c: load_asset engram_proj'),
                         ('prompts.bin', 'x5v6_main.c: load_asset prompts')]:
        arenas.append(dict(name=name, size_bytes=assets[name]['bytes'], address=None, source=source))
    arenas += [dict(name='engram_norms', size_bytes=assets['engram_norms.bin']['bytes'], address=None, source='x5v6_main.c: memalign ENGRAM_NORMS_BYTES'),
               dict(name='dot guard buffer', size_bytes=65664, address=None, source='x5v6_main.c: memalign DOT_BYTES + 2 * GUARD_BYTES')]
    rows = ledger(sec, parts, used, total)
    if high != END-BASE-total+used: raise ValueError('sampled high-water formula mismatch')
    missing = sum(r['size_bytes'] for r in rows if r['name'] == 'UNACCOUNTED')
    print(json.dumps(dict(elf_sha256=sha, capture=str(a.physical_run), rows=rows,
                          total_bytes=END-BASE, unaccounted_bytes=missing,
                          sampled_heap_used_bytes=used, sampled_heap_free_bytes=total-used,
                          sampled_rdram_highwater_bytes=high, heap_arena_descriptors=arenas,
                          stack={'static_bound_bytes': None, 'measured_bytes': None,
                                 'note': 'No complete library/interrupt/indirect-call bound; run audit_rdram_peak.py. Stack paint is opt-in on a later diagnostic ROM.'},
                          note='Arena descriptors are subsets of HEAP, not additional partition rows; allocations and peak need not be simultaneous.'), indent=2))
    return 1 if missing else 0

if __name__ == '__main__':
    raise SystemExit(main())

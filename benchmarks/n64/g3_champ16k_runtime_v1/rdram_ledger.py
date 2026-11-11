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

from status_resolutions import bytes_for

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


def ledger(allocated, parts, heap_used, heap_total, guarded=True):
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
    heap_top = END - 65536 - (64 if guarded else 0)
    if heap_total != heap_top-pos or not 0 <= heap_used <= heap_total:
        raise ValueError('capture heap total does not match ELF and guarded heap ABI')
    add('HEAP', pos, heap_top, 'libdragon heap ABI and sampled mallinfo',
        sampled_used_bytes=heap_used, sampled_free_bytes=heap_total-heap_used)
    if guarded:
        add('heap guard', heap_top, heap_top+64, 'runtime_guard.h')
    add('stack reserve', END-65536, END, 'libdragon heap ABI', measured_highwater_bytes=None)
    if sum(r['size_bytes'] for r in rows) != END-BASE: raise ValueError('partition error')
    return rows



def framebuffer_descriptor(width, height, source):
    """Describe one live RGBA16 pixel plane within the aggregate heap."""
    return dict(name='framebuffer pixel plane', size_bytes=bytes_for(width, height),
                address=None, alignment_bytes=64, source=source, criterion='1',
                criterion_reason='architecturally required live display scanout',
                touches_per_token='source-derived: display scanout, continuous')


def framebuffer_comparison():
    baseline = framebuffer_descriptor(256, 240, 'legacy 256x240 RGBA16 single buffer')
    candidate = framebuffer_descriptor(160, 120, 'proposed 160x120 RGBA16 single buffer')
    return dict(baseline=baseline, candidate=candidate,
                freed_bytes=baseline['size_bytes'] - candidate['size_bytes'],
                note='Pixel planes only; candidate is not evidence of visitor migration or TV legibility.')


def classify_visitor(row):
    """Conservative linked-image residency proposals, not measured access counts."""
    name, section = row['name'], row.get('section', '')
    tokenizer = {
        '.rodata.demo_merges': 'prompt encoding only; variable binary searches per prompt',
        '.rodata.demo_byte_ids': 'prompt encoding only; once per input byte',
        '.rodata.demo_token_offsets': 'two offsets per emitted token plus prompt encoding',
        '.rodata.demo_token_pool': 'one variable-length piece per emitted token',
    }
    if name in tokenizer:
        return 'MOVE:cart-sdram', 'owner requires tokenizer tables on SC64', 'source-derived: '+tokenizer[name]
    if name == '.bss.hw_log':
        return 'MOVE:drop-in-production', 'telemetry capture ring; production replacement needed', 'source-derived: diagnostic writes; count varies'
    if name.startswith(('.bss.g3_prof_', '.bss.g3_busy_')):
        return 'MOVE:drop-in-production', 'profiling counters, not model state', 'source-derived: instrumentation-dependent'
    if name == 'UNACCOUNTED':
        raise ValueError('unaccounted memory cannot be classified')
    if name == 'HEAP':
        return '2', 'address reservation for mixed dynamic working and transfer allocations; not an individual residency decision', 'source-derived: mixed and unmeasured'
    if name == 'stack reserve':
        return '3', 'CPU and interrupt stack reservation', 'source-derived: every call/interrupt; peak unmeasured'
    if name in ('heap guard', 'reserved low memory', 'inter-section alignment') or name == '*fill*':
        return '3', 'ABI, guard, or linker alignment; no movable object', 'source-derived: not directly accessed'
    if section in ('.intvectors', '.text'):
        return '3', 'linked CPU/RSP dispatch or exception code; pageable refactoring not established', 'source-derived: varies; unmeasured'
    if section in ('.bss', '.sbss', '.data', '.sdata'):
        return '1', 'linked live runtime state or RSP image; individual cold objects require further analysis', 'source-derived: varies; unmeasured'
    if section in ('.rodata', '.ctors', '.MIPS.abiflags', '.eh_frame'):
        return '3', 'linked code constants or ABI metadata; safe paging not established', 'source-derived: varies; unmeasured'
    raise ValueError('unclassified visitor row: '+name+' '+section)


def annotate_visitor(rows):
    for row in rows:
        criterion, reason, touches = classify_visitor(row)
        if criterion not in ('1', '2', '3', 'MOVE:cart-sdram', 'MOVE:flash', 'MOVE:drop-in-production') or not reason or not touches:
            raise ValueError('missing residency decision')
        row.update(criterion=criterion, criterion_reason=reason, touches_per_token=touches)
    return rows

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('build', nargs='?', type=Path, help='g5l2 build directory')
    p.add_argument('--physical-run', type=Path)
    p.add_argument('--framebuffer-comparison', action='store_true', help='compare legacy and candidate pixel-plane bytes')
    p.add_argument('--tool-prefix', default='mips64-elf-')
    p.add_argument('--visitor', action='store_true', help='visitor build and its visitor-run receipt')
    p.add_argument('--base', type=Path, help='visitor source base build (for runtime arena sizes)')
    a = p.parse_args()
    if a.framebuffer_comparison:
        if a.build is not None or a.physical_run is not None:
            p.error('--framebuffer-comparison does not take a build or capture')
        print(json.dumps(framebuffer_comparison(), indent=2))
        return 0
    if a.build is None or a.physical_run is None:
        p.error('build and --physical-run are required')
    elf = a.build/'build/obj/e2e_decoder_v1.elf'
    mp = a.build/'build/obj/e2e_decoder_v1.map'
    inputs = json.loads((a.physical_run/'inputs.json').read_text())
    result = json.loads((a.physical_run/'result.json').read_text())
    sha = hashlib.sha256(elf.read_bytes()).hexdigest()
    if sha != inputs.get('elf' if a.visitor else 'elf_sha256') or not result.get('passed'):
        raise ValueError('capture is not a passing run of this ELF')
    if a.visitor:
        identity = json.loads((a.build/'build_identity.json').read_text())
        if sha != identity['elf_sha256'] or inputs['rom'] != identity['rom_sha256']:
            raise ValueError('visitor receipt does not match build identity')
        sec = sections(subprocess.check_output([a.tool_prefix+'readelf', '-W', '-S', str(elf)], text=True))
        parts = contributions(mp.read_text(), sec)
        static_end = max(start+size for _, start, size in sec)
        total = END-65536-static_end
        high = result['rdram_highwater']
        used = high - (END-BASE-total)
        rows = annotate_visitor(ledger(sec, parts, used, total, guarded=False))
        if identity.get('stack_paint'):
            sample = result.get('stack_paint')
            if not sample or not 0 < sample['observed_bytes'] <= 65536:
                raise ValueError('missing or invalid measured stack paint')
            stack_row = next(r for r in rows if r['name'] == 'stack reserve')
            stack_row['measured_highwater_bytes'] = sample['observed_bytes']
            stack_row['measurement_scope'] = 'painted writes after startup, not a worst-case bound'
            stack_row['criterion_reason'] = 'CPU and interrupt stack; paint observed post-startup writes'
        missing = sum(r['size_bytes'] for r in rows if r['name'] == 'UNACCOUNTED')
        move = sum(r['size_bytes'] for r in rows if r['criterion'].startswith('MOVE:'))
        arenas = [framebuffer_descriptor(256, 240,
                    'visitor_ui.c: display_init(256x240, 16bpp, 1)')]
        if a.base:
            manifest = json.loads((a.base/'manifest.json').read_text())
            if manifest['rom_sha256'] != identity['base_rom_sha256']:
                raise ValueError('visitor base does not match identity')
            geom = manifest['geometry']
            if geom['ring_bytes'] != geom['slot_bytes']*geom['slots']:
                raise ValueError('inconsistent base ring geometry')
            arenas.append(dict(name='PI ring slots', size_bytes=geom['ring_bytes'], address=None,
                               source='x5v6_main.c: core_buffer = memalign; base manifest geometry',
                               criterion='2', criterion_reason='overlapping DMA transfer ring',
                               touches_per_token='source-derived: once per streamed layer'))
            for asset, source in [('x5_resident.bin','visitor_guest_reset: load_asset resident'),
                                  ('z3_head.bin','guest_binding.h: g3_setup'),
                                  ('g3_router.bin','guest_binding.h: g3_setup'),
                                  ('engram_kv_fused.bin','main.c: load_asset engram_proj')]:
                arenas.append(dict(name=asset, size_bytes=identity['cart_layout'][asset]['bytes'], address=None,
                                   source=source, criterion='1',
                                   criterion_reason='used by model execution; alternative streaming cost remains open',
                                   touches_per_token='source-derived: model-dependent; unmeasured'))
        print(json.dumps(dict(elf_sha256=sha, capture=str(a.physical_run), rows=rows,
                              total_bytes=END-BASE, unaccounted_bytes=missing,
                              sampled_heap_used_bytes=used, sampled_heap_free_bytes=total-used,
                              sampled_rdram_highwater_bytes=high, move_candidate_bytes=move,
                              heap_arena_descriptors=arenas,
                              note='Visitor heap free is aggregate; criteria are preliminary source-derived proposals.'), indent=2))
        return 1 if missing else 0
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

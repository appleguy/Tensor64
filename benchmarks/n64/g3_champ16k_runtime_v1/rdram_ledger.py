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


def status_display_comparison():
    """Pixel planes (heap, libdragon surface_alloc) and the SD-font strip buffer (.bss) per arm.

    legacy 256x240: pre-status single buffer; current: t64_status 320x64 workload HUD plus its
    16-row strip buffer; small: T64_STATUS_SMALL 160x32, ROM 8x8 font, no strip buffer.
    """
    strip_current = 16 * 320 * 2
    arms = dict(
        legacy_256x240=dict(plane=framebuffer_descriptor(256, 240, 'legacy 256x240 RGBA16 single buffer'), strip_bss_bytes=0),
        current_320x64=dict(plane=framebuffer_descriptor(320, 64, 't64_status.c workload HUD, display_init 320x64'),
                            strip_bss_bytes=strip_current),
        small_160x32=dict(plane=framebuffer_descriptor(160, 32, 't64_status.c T64_STATUS_SMALL, display_init 160x32'),
                          strip_bss_bytes=0))
    for arm in arms.values():
        arm['total_bytes'] = arm['plane']['size_bytes'] + arm['strip_bss_bytes']
    small = arms['small_160x32']['total_bytes']
    return dict(arms=arms,
                freed_vs_legacy_bytes=arms['legacy_256x240']['total_bytes'] - small,
                freed_vs_current_bytes=arms['current_320x64']['total_bytes'] - small,
                note='Plane is heap (libdragon surface_alloc), not address-pinned; strip buffer is linked .bss.')


def classify_visitor(row):
    """Unproven linked residency is MOVE:review, never a blanket 1 or 3."""
    name, section = row['name'], row.get('section', '')
    tokenizer = {
        '.rodata.demo_merges': 'prompt-only merge/rank search',
        '.rodata.demo_byte_ids': 'one lookup per ASCII prompt byte',
        '.rodata.demo_token_offsets': 'one offset lookup per decoded token',
        '.rodata.demo_token_pool': 'one variable-length piece per decoded token',
    }
    if name in tokenizer:
        return ('MOVE:cart-sdram', 'SC64 tokenizer asset replaces linked table: '+tokenizer[name],
                'source-derived: '+tokenizer[name])
    if name == '.bss.hw_log' or name.startswith(('.bss.g3_prof_', '.bss.g3_busy_')):
        return ('MOVE:drop-in-production', 'diagnostic-only telemetry, not model state; remove after capsule audit',
                'source-derived: instrumentation-dependent')
    if name == 'UNACCOUNTED':
        raise ValueError('unaccounted memory cannot be classified')
    if name == 'HEAP':
        return ('MOVE:split-heap', 'allocator reserve mixes working arrays, transient DMA and free bytes; per-allocation map required',
                'source-derived: sampled aggregate used/free; per-object liveness unknown')
    if name == 'stack reserve':
        return ('3', 'CPU and interrupt ABI needs a stack; 64 KiB reservation is not a measured requirement',
                'source-derived: per-call writes; post-startup paint separately measured')
    if name in ('heap guard', 'reserved low memory', 'inter-section alignment') or name == '*fill*':
        return ('3', 'ELF/ABI guard or linker padding, not a relocatable payload',
                'source-derived: no independent accesses')
    if section in ('.intvectors', '.ctors', '.MIPS.abiflags', '.eh_frame'):
        return ('3', 'startup/exception vector or mandatory linker/ABI metadata',
                'source-derived: startup or exception only')
    if name in ('.bss.state', '.bss.model', '.bss.shell', '.bss.backend', '.bss.stream',
                '.bss.eng_q6', '.bss.eng_q6_pre', '.bss.eng_xa', '.bss.eng_xb',
                '.bss.eng_xtmp', '.bss.eng_x', '.bss.eng_q', '.bss.eng_rows'):
        return ('1', 'named active model execution or visitor UI mutable state',
                'source-derived: recurring live decode/UI accesses; per-token count unmeasured')
    if name in ('.bss.sd_buf', '.bss.sd_buf2', '.bss.__cart_buf', '.bss.usb_buffer_align'):
        return ('2', 'named SD/PI staging; buffer size still subject to minimum-ring audit',
                'source-derived: transfer staging, exact frequency unmeasured')
    if section == '.data' and ('rsp_scaled_i4.o' in row['source'] or 'rsp_attention_kv.o' in row['source']):
        return ('1', 'RSP microcode staging for active G3 kernel',
                'source-derived: GEMV or attention RSP image loads')
    if name.startswith(('.text.visitor_ui_run', '.text.visitor_guest_reset',
                        '.text.stream_prepare_layer', '.text.e_step', '.text.attention')):
        return ('1', 'named visitor dispatch or active decode function',
                'source-derived: execution in decode/frame loop; counts unmeasured')
    if name == '.text.x5v6_text_pad':
        return ('MOVE:drop-in-production', 'I-cache alias experimental pad, no executed instructions',
                'source-derived: linker pad')
    if section in ('.text', '.rodata', '.bss', '.sbss', '.data', '.sdata'):
        return ('MOVE:review', 'no symbol-level hotness, minimal buffer, or mandatory-residency proof: '
                +name+' from '+row['source'],
                'source-derived: profile and overlay safety proof required')
    raise ValueError('unclassified visitor row: '+name+' '+section)


def annotate_visitor(rows):
    for row in rows:
        criterion, reason, touches = classify_visitor(row)
        if criterion not in ('1', '2', '3', 'MOVE:cart-sdram', 'MOVE:flash', 'MOVE:drop-in-production', 'MOVE:review', 'MOVE:split-heap') or not reason or not touches:
            raise ValueError('missing residency decision')
        row.update(criterion=criterion, criterion_reason=reason, touches_per_token=touches)
    return rows

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('build', nargs='?', type=Path, help='g5l2 build directory')
    p.add_argument('--physical-run', type=Path)
    p.add_argument('--framebuffer-comparison', action='store_true', help='compare legacy and candidate pixel-plane bytes')
    p.add_argument('--status-display-comparison', action='store_true', help='legacy 256x240 vs current 320x64 vs small 160x32 status bytes')
    p.add_argument('--tool-prefix', default='mips64-elf-')
    p.add_argument('--visitor', action='store_true', help='visitor build and its visitor-run receipt')
    p.add_argument('--base', type=Path, help='visitor source base build (for runtime arena sizes)')
    p.add_argument('--stack-proxy-build', type=Path, help='separately linked painted visitor ELF')
    p.add_argument('--stack-proxy-run', type=Path, help='matching physical stack-paint receipt; proxy only')
    a = p.parse_args()
    if a.status_display_comparison:
        print(json.dumps(status_display_comparison(), indent=2))
        return 0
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
        stack_row = next(r for r in rows if r['name'] == 'stack reserve')
        stack_evidence = None
        if identity.get('stack_paint'):
            sample = result.get('stack_paint')
            if not sample or not 0 < sample['observed_bytes'] <= 65536:
                raise ValueError('missing or invalid matching measured stack paint')
            stack_evidence = dict(evidence_class='MEASURED-PHYS', matched_elf=True,
                                  elf_sha256=sha, rom_sha256=identity['rom_sha256'],
                                  capture=str(a.physical_run), observed_bytes=sample['observed_bytes'])
        if a.stack_proxy_build and not a.stack_proxy_run:
            raise ValueError('stack proxy build requires a matching run')
        if a.stack_proxy_run:
            proxy_inputs = json.loads((a.stack_proxy_run/'inputs.json').read_text())
            proxy_result = json.loads((a.stack_proxy_run/'result.json').read_text())
            proxy_sha = proxy_inputs.get('elf')
            proxy_rom = proxy_inputs.get('rom')
            binary_verified = False
            if a.stack_proxy_build:
                proxy_identity = json.loads((a.stack_proxy_build/'build_identity.json').read_text())
                proxy_elf = a.stack_proxy_build/'build/obj/e2e_decoder_v1.elf'
                binary_verified = hashlib.sha256(proxy_elf.read_bytes()).hexdigest() == proxy_sha
                if (not proxy_identity.get('stack_paint') or not binary_verified or
                    proxy_sha != proxy_identity['elf_sha256'] or
                    proxy_rom != proxy_identity['rom_sha256']):
                    raise ValueError('stack proxy ELF/hash identity mismatch')
            if (not isinstance(proxy_sha, str) or len(proxy_sha) != 64 or
                not isinstance(proxy_rom, str) or len(proxy_rom) != 64 or
                not proxy_result.get('passed') or
                proxy_result.get('rom_sha256') != proxy_rom or
                proxy_result.get('prompt') != proxy_inputs.get('prompt')):
                raise ValueError('stack proxy receipt mismatch')
            sample = proxy_result.get('stack_paint')
            if (not isinstance(sample, dict) or
                type(sample.get('observed_bytes')) is not int or
                not 0 < sample['observed_bytes'] <= 65536 or
                not sample.get('paint_hit')):
                raise ValueError('missing or invalid proxy stack paint')
            if stack_evidence:
                raise ValueError('matched stack paint must not be replaced by proxy')
            stack_evidence = dict(evidence_class='MEASURED-PHYS', matched_elf=False,
                                  binary_sha_verified=binary_verified,
                                  elf_sha256=proxy_sha, rom_sha256=proxy_rom,
                                  capture=str(a.stack_proxy_run), observed_bytes=sample['observed_bytes'])
            stack_row['measured_highwater_bytes'] = stack_evidence['observed_bytes']
            stack_row['measurement_scope'] = ('painted writes after startup, matched ELF, not worst case'
                                               if stack_evidence['matched_elf'] else
                                               'separate linked diagnostic ROM, post-startup lower bound only')
            stack_row['criterion_reason'] += '; '+stack_row['measurement_scope']
        cart_asset = identity.get('cart_layout', {}).get('visitor_tok.bin')
        linked_names = {r['name'] for r in rows}
        table_names = {'.rodata.demo_merges', '.rodata.demo_byte_ids',
                       '.rodata.demo_token_offsets', '.rodata.demo_token_pool'}
        if cart_asset:
            if linked_names & table_names:
                raise ValueError('SC64 tokenizer and linked tables coexist')
            tokenizer_location = 'cart_sdram'
        else:
            if not table_names <= linked_names:
                raise ValueError('legacy visitor tokenizer tables missing')
            tokenizer_location = 'rdram'
        missing = sum(r['size_bytes'] for r in rows if r['name'] == 'UNACCOUNTED')
        move = sum(r['size_bytes'] for r in rows if r['criterion'] in
                   ('MOVE:cart-sdram', 'MOVE:drop-in-production'))
        review = sum(r['size_bytes'] for r in rows if r['criterion'] == 'MOVE:review')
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
        print(json.dumps(dict(ledger_version='visitor-v2', tokenizer_location=tokenizer_location,
                              tokenizer_cart_asset=cart_asset, stack_measurement=stack_evidence,
                              tokenizer_sha256=identity['tokenizer_sha256'],
                              id_map_sha256=identity['id_map_sha256'],
                              base_rom_sha256=identity['base_rom_sha256'],
                              review_required_bytes=review, rom_sha256=identity['rom_sha256'],
                              elf_sha256=sha, capture=str(a.physical_run), rows=rows,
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

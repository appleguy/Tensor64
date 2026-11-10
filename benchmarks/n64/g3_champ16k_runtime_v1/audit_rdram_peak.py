#!/usr/bin/env python3
"""Inventory linked RDRAM, stack records, call edges and allocation sites.

This is a fail-closed audit, not an allocator/stack proof: stripped third-party
libraries and indirect calls require bounds/targets not represented in .su.
Pass the actual build directory (g5l2), not source from a different ROM.
"""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path


def run(*argv):
    return subprocess.check_output(argv, text=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('build', type=Path)
    p.add_argument('--tool-prefix', default='mips64-elf-')
    p.add_argument('--physical-run', type=Path, help='completed run directory with inputs/result/telemetry')
    p.add_argument('--limit', type=int, default=7597480)
    a = p.parse_args()
    obj = a.build / 'build/obj'
    elf = obj / 'e2e_decoder_v1.elf'
    mapfile = obj / 'e2e_decoder_v1.map'
    symbols = {}
    for line in run(a.tool_prefix+'nm', '-n', str(elf)).splitlines():
        m = re.fullmatch(r'([0-9a-fA-F]+)\s+\S\s+(\S+)', line)
        if m: symbols[m[2]] = int(m[1], 16)
    end = symbols['__bss_end']
    sections = []
    for line in run(a.tool_prefix+'readelf', '-W', '-S', str(elf)).splitlines():
        m = re.match(r'\s*\[\s*\d+\]\s+(\S+)\s+(\S+)\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+(\S+)', line)
        if m and 'A' in m[5] and int(m[4], 16):
            sections.append({'name':m[1], 'type':m[2], 'address':hex(int(m[3], 16)),
                             'bytes':int(m[4], 16), 'flags':m[5]})
    if not sections: raise ValueError('no allocated ELF sections found')
    link_map = mapfile.read_text()
    if not re.search(r'0x0*%x\s+__bss_end\s*=' % end, link_map, re.I):
        raise ValueError('ELF/map BSS ends disagree')
    # 0x80000000 is the physical RDRAM base used by this linked image.
    if not 0x80000000 <= end < 0x80800000:
        raise ValueError('BSS end outside 8 MiB cached RDRAM')
    sampled = None
    if a.physical_run:
        inputs = json.loads((a.physical_run / 'inputs.json').read_text())
        result = json.loads((a.physical_run / 'result.json').read_text())
        if hashlib.sha256(elf.read_bytes()).hexdigest() != inputs['elf_sha256']:
            raise ValueError('physical-run ELF does not match the audited ELF')
        if not result.get('passed'):
            raise ValueError('physical run did not pass replay comparison')
        telemetry = (a.physical_run / 'telemetry.txt').read_text()
        values = re.findall(r'^T64BENCH,G3_SUSTAINED_DONE,.*?rdram_highwater_bytes=(\d+)', telemetry, re.M)
        if len(values) != 1: raise ValueError('missing or ambiguous sampled RDRAM')
        sampled = int(values[0])
    stack = {}
    duplicate = []
    dynamic = []
    for f in sorted(obj.glob('*.su')):
        for line in f.read_text().splitlines():
            parts = line.rsplit('\t', 2)
            if len(parts) != 3: raise ValueError(f'malformed .su: {f}: {line}')
            name = parts[0].rsplit(':', 1)[-1]
            n = int(parts[1]); kind = parts[2]
            if name in stack: duplicate.append(name)
            stack[name] = max(n, stack.get(name, 0))
            if kind != 'static': dynamic.append([name, kind])
    asm = run(a.tool_prefix+'objdump', '-d', str(elf))
    edges = set(); indirect = {}; current = None
    for line in asm.splitlines():
        m = re.match(r'^([0-9a-f]+) <([^>]+)>:$', line)
        if m:
            current = m[2]
            continue
        if not current: continue
        m = re.search(r'\b(jal|bal|j)\s+[0-9a-f]+\s+<([^>]+)>', line)
        if m:
            target = m[2].split('+', 1)[0]
            if target != current and not target.startswith('.'):
                edges.add((current, target))
        if re.search(r'\bjalr\b', line): indirect[current] = indirect.get(current, 0) + 1
    source = a.build / 'source/benchmarks/n64'
    calls = []
    pattern = re.compile(r'\b(malloc|calloc|realloc|memalign|aligned_alloc|free)\s*\(')
    for f in sorted(source.rglob('*')):
        if f.suffix not in ('.c', '.h'): continue
        for n, line in enumerate(f.read_text(errors='replace').splitlines(), 1):
            if pattern.search(line) and not line.lstrip().startswith(('*', '//')):
                calls.append({'file':str(f.relative_to(source)), 'line':n, 'source':line.strip()})
    unresolved = sorted({dst for _, dst in edges if dst not in stack})
    adjacency = {}
    for src, dst in edges: adjacency.setdefault(src, set()).add(dst)
    # Diagnostic only: estimated sum over known-frame direct paths.
    # Missing callees, indirect calls, recursion and interrupts make this a
    # partial estimate, never a stack safety proof.
    def direct_estimate(root):
        memo = {}
        cycles = set()
        def visit(node, path):
            if node in path:
                cycles.add(node)
                return 0
            if node not in stack: return 0
            if node in memo: return memo[node]
            value = stack[node] + max((visit(n, path | {node}) for n in adjacency.get(node, ())), default=0)
            memo[node] = value
            return value
        result = visit(root, set())
        return {'bytes':result, 'cycles':sorted(cycles), 'root_has_frame':root in stack}
    direct = {root:direct_estimate(root) for root in sorted(set(stack) | {'__MI_handler'})}
    report = {'elf':str(elf), 'allocated_sections':sections, 'elf_static_end':hex(end), 'link_prefix_bytes':end-0x80000000,
              'strict_limit_bytes':a.limit, 'sampled_highwater_bytes':sampled,
              'sampled_margin_bytes':None if sampled is None else a.limit-sampled,
              'stack_usage_files':[f.name for f in sorted(obj.glob('*.su'))],
              'stack_frames_bytes':dict(sorted(stack.items())), 'dynamic_frames':dynamic,
              'ambiguous_frame_names':sorted(set(duplicate)),
              'known_direct_stack_path_estimates':direct,
              'direct_call_edges':[list(e) for e in sorted(edges)],
              'indirect_callers':indirect, 'targets_without_stack_record':unresolved,
              'unfiltered_candidate_source_allocation_sites':calls,
              'proof':'OPEN', 'open_bounds':[
                  'Linked library/assembly frames and interrupt entry paths lack complete -fstack-usage records; indirect call targets and recursion are not resolved.',
                  'Allocator/library-internal allocation sizes, alignment/metadata, fragmentation and simultaneous lifetimes are not statically bounded by the source-site inventory.',
                  'The heap-to-stack separation and worst-case combined task/interrupt stack have not been established.' ]}
    print(json.dumps(report, indent=2))
    return 2

if __name__ == '__main__':
    raise SystemExit(main())

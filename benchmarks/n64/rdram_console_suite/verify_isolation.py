#!/usr/bin/env python3
"""Check placement and per-window PI readbacks against a stock build."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from pi_profile import validate_windows

TARGETS = {0: [(0, 0x200000)], 2: [(0x200000, 0x400000)],
           4: [(0x400000, 0x800000)], 6: [(0x400000, 0x800000)]}
TARGET = TARGETS[2]

def reject_overlap(name, start, end):
    if end <= start or any(start < b and a < end for a, b in TARGET):
        raise ValueError(f"{name} overlaps target timing domain or is empty: {start:x}-{end:x}")

def verify_layout(sections):
    found = 0
    intervals = []
    lines = sections.splitlines()
    for i, line in enumerate(lines[:-1]):
        m = re.match(r"\s*\d+\s+(\.\S+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+", line)
        if m and 'ALLOC' in lines[i+1]:
            name, size, vma = m.groups()
            start, length = int(vma, 16) & 0x1fffffff, int(size, 16)
            if length:
                reject_overlap(name, start, start + length)
                if start + length > 0x80000: raise ValueError(f"{name} outside island image")
                intervals.append((start, start + length))
                found += 1
    if not found: raise ValueError('no allocated sections')
    reject_overlap('stack reservation', 0x80000, 0x1f0000)
    reject_overlap('exception vectors', 0, 0x400)
    reject_overlap('PI reference buffers', 0x100000, 0x153000)
    return intervals

def main():
    global TARGET
    p = argparse.ArgumentParser()
    p.add_argument('--build', type=Path, required=True)
    p.add_argument('--capture', type=Path)
    p.add_argument('--selector', type=int, choices=sorted(TARGETS), default=2)
    args = p.parse_args()
    TARGET = TARGETS[args.selector]
    receipt = json.loads((args.build / 'build_receipt.json').read_text())
    for filename, key in [('t64_rdram_console_suite.z64', 'rom_sha256'),
                          ('elf_sections.txt', 'elf_section_map_sha256'),
                          ('t64_rdram_console_suite.elf', 'elf_sha256')]:
        if hashlib.sha256((args.build / filename).read_bytes()).hexdigest() != receipt[key]:
            raise ValueError(f'{filename} hash mismatch')
    intervals = verify_layout((args.build / 'elf_sections.txt').read_text())
    if args.capture:
        rows = [x[x.index('T64RDSUITE,'):] for x in args.capture.read_text(errors='replace').splitlines() if 'T64RDSUITE,' in x]
        addresses = {}
        windows = {}
        for row in rows:
            parts = row.split(',')
            fields = dict(x.split('=', 1) for x in parts[2:] if '=' in x)
            if parts[1] == 'ADDR': addresses[fields['name']] = fields
            if parts[1] == 'PIWINDOW':
                key = (fields['case'], int(fields['rep']))
                if key in windows: raise ValueError('duplicate PI window')
                windows[key] = fields
        for name in ('main', 'canary', 'stack', 'heap_end'):
            f = addresses[name]; start = int(f['phys'], 16)
            reject_overlap(name, start, start + max(1, int(f['bytes'])))
            if start >= 0x200000: raise ValueError(f'{name} outside chip 0')
            if name in ('main', 'canary') and not any(a <= start and start + max(1, int(f['bytes'])) <= b for a, b in intervals):
                raise ValueError(f'{name} outside linked sections')
        cases = json.loads((args.build / 'case_list.json').read_text())
        validate_windows(list(windows.values()), cases, receipt, historical_isolation=True)
    scope = "layout and PI capture" if args.capture else "layout only"
    print(f"selector-{args.selector} {scope} verified, excluded={TARGET}")

if __name__ == '__main__': main()

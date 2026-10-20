#!/usr/bin/env python3
"""Report VR4300 I-cache (16 KiB direct-mapped, 32 B lines) index overlap between ELF symbols; exit 1 on overlap."""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path

CACHE_BYTES = 16384
LINE_BYTES = 32
LINES = CACHE_BYTES // LINE_BYTES
DEFAULT_NM = '/Users/tech/.local/share/n64-toolchain/bin/mips64-elf-nm'


def parse_nm(text: str) -> dict[str, tuple[int, int]]:
    """Parse `nm -S` output lines '<addr> <size> <type> <name>' into {name: (addr, size)}."""
    syms: dict[str, tuple[int, int]] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 4 or parts[2] not in 'tTwW':
            continue
        syms.setdefault(parts[3], (int(parts[0], 16), int(parts[1], 16)))
    return syms


def line_set(addr: int, size: int) -> set[int]:
    if size <= 0:
        size = 1
    return {(a >> 5) & (LINES - 1) for a in range(addr & ~(LINE_BYTES - 1), addr + size, LINE_BYTES)}


def check_pairs(syms: dict[str, tuple[int, int]], pairs: list[tuple[str, str]]) -> list[dict]:
    out = []
    for a, b in pairs:
        for n in (a, b):
            if n not in syms:
                raise KeyError(f'symbol not found in ELF: {n}')
        la, lb = line_set(*syms[a]), line_set(*syms[b])
        ov = sorted(la & lb)
        out.append({'pair': f'{a}:{b}', 'a_addr': f'0x{syms[a][0]:08x}', 'a_size': syms[a][1],
                    'b_addr': f'0x{syms[b][0]:08x}', 'b_size': syms[b][1],
                    'overlap_lines': len(ov), 'overlap_line_indices': ov, 'overlap': bool(ov)})
    return out


def run(elf: Path, pairs: list[tuple[str, str]], nm: str = DEFAULT_NM) -> dict:
    text = subprocess.check_output([nm, '-S', '--defined-only', str(elf)], text=True)
    results = check_pairs(parse_nm(text), pairs)
    return {'schema': 'tensor64-icache-alias-check-v1', 'elf': str(elf), 'icache_bytes': CACHE_BYTES,
            'line_bytes': LINE_BYTES, 'results': results, 'any_overlap': any(r['overlap'] for r in results)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--elf', type=Path, required=True)
    ap.add_argument('--pair', action='append', required=True, help='SYMA:SYMB (repeatable)')
    ap.add_argument('--nm', default=DEFAULT_NM)
    a = ap.parse_args()
    pairs = [tuple(p.split(':', 1)) for p in a.pair]
    rep = run(a.elf, pairs, a.nm)
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 1 if rep['any_overlap'] else 0


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""Project linked memory change against locked historical A highwater.

This is not a measurement or an upper bound on dynamic stack/heap usage.
"""
import json
from pathlib import Path
import subprocess
import sys
import verify_build

LOCK = Path(__file__).resolve().parent.parent / 'BUILD_LOCK.json'
NM = '/Users/tech/.local/share/n64-toolchain/bin/mips64-elf-nm'


def project(locked, end, ring_extra):
    base = locked['baseline_physical_highwater_bytes']
    static_delta = end - locked['off_elf']['static_end']
    projected = base + static_delta + ring_extra
    return {'historical_control_highwater_bytes': base, 'linked_extent_delta_bytes': static_delta,
            'ring_extra_bytes': ring_extra, 'projected_highwater_bytes': projected,
            'hard_margin_bytes': locked['hard_limit_bytes'] - projected,
            'strict_tier_bytes': locked['strict_tier_bytes'],
            'beyond_strict': projected > locked['strict_tier_bytes'],
            'measured_for_this_rom': False, 'is_upper_bound': False}


def inspect(root):
    root = Path(root)
    ident = verify_build.verify(root)
    elf = root / 'g5l2/x5v6_g5l2.elf'
    lines = subprocess.check_output([NM, '-n', str(elf)], text=True).splitlines()
    ends = [int(x.split()[0], 16) for x in lines if x.split()[-1:] == ['__bss_end']]
    if len(ends) != 1:
        raise ValueError('ELF missing or duplicate __bss_end')
    lock = json.loads(LOCK.read_text())['memory']
    result = project(lock, ends[0], lock['extra_ring_bytes'] if ident['arm'] == 'B' else 0)
    result.update(arm=ident['arm'], mode=ident['mode'], rom_sha256=ident['rom_sha256'])
    if result['hard_margin_bytes'] < 0:
        raise ValueError('projected hard limit exceeded')
    return result

if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('at least one staged build path is required')
    for path in sys.argv[1:]: print(json.dumps(inspect(path), sort_keys=True))

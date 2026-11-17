#!/usr/bin/env python3
"""Make the sector-padded Falcon SD image and collision-checked extent manifest."""
import argparse
import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path

SECTOR = 512
START_LBA = 9_400_000
RESERVED = ((8_500_000, 9_338_875), (8_410_000, 8_415_439),
            (414_208, 1_253_119), (8_386_608, 8_399_487),
            (8_400_000, 8_405_439))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pack', type=Path)
    ap.add_argument('--bank', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    args = ap.parse_args()
    size = args.pack.stat().st_size
    with args.pack.open('rb') as src:
        header = src.read(16)
    if len(header) != 16 or header[:8] != b'T64FHM01' or struct.unpack_from('>I', header, 12)[0] != size:
        raise ValueError(f'{args.pack}: invalid T64FHM01 size/header')
    sectors = (size + SECTOR - 1) // SECTOR
    last = START_LBA + sectors - 1
    if any(START_LBA <= hi and lo <= last for lo, hi in RESERVED):
        raise ValueError(f'Falcon extent {START_LBA}..{last} overlaps reserved range')
    args.bank.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.bank.parent, delete=False) as dst:
        temp = Path(dst.name)
        with args.pack.open('rb') as src:
            for block in iter(lambda: src.read(1 << 20), b''):
                dst.write(block)
        dst.write(bytes(sectors * SECTOR - size))
    os.replace(temp, args.bank)
    pack_sha, bank_sha = sha256(args.pack), sha256(args.bank)
    doc = {
        'schema': 't64-falcon-sd-v1',
        'pack': {'path': args.pack.name, 'bytes': size, 'sha256': pack_sha},
        'bank': {'path': args.bank.name, 'bytes': sectors * SECTOR, 'sha256': bank_sha},
        'engram_layout': {
            'sector_bytes': SECTOR, 'start_lba': START_LBA, 'last_lba': last,
            'sectors_needed': sectors, 'sector_extents': [[START_LBA, sectors]],
        },
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
    print(f'pack_bytes={size} pack_sha256={pack_sha}')
    print(f'bank_bytes={sectors * SECTOR} bank_sha256={bank_sha}')
    print(f'extent={START_LBA}..{last} sectors={sectors}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

"""Full SOL11 SD extents. No card access; raw rows and bank are separate files.

The index is the guest's arithmetic x5r_lba/x5r_lookup contract: eight
sequential tables at LBA 8192, four 128-byte slots per 512-byte sector.
Each slot starts with exactly 34 source bytes (32 packed INT4 + BE FP16).
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

BASE_LBA = 8192
ROWS = (98317,) * 4 + (163841,) * 4
ROW_BYTES = 34
SLOTS = 4
SECTOR = 512


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while b := f.read(1024 * 1024):
            h.update(b)
    return h.hexdigest()


def synthetic_tables(checkpoint: Path, output: Path) -> list[Path]:
    """Model-bound pseudo-random rows, NOT weights read from the checkpoint."""
    checkpoint_hash = sha_file(checkpoint)
    seed = int.from_bytes(bytes.fromhex(checkpoint_hash)[:16], 'big')
    rng = np.random.default_rng(seed)
    output.mkdir(exist_ok=False)
    paths = []
    for j, n in enumerate(ROWS):
        p = output / f'table{j}.rows34'
        with p.open('xb') as f:
            for start in range(0, n, 8192):
                count = min(8192, n-start)
                rows = np.empty((count, ROW_BYTES), dtype=np.uint8)
                rows[:, :32] = rng.integers(0, 256, (count, 32), dtype=np.uint8)
                rows[:, 32] = 0x30  # positive finite BE FP16 scale
                rows[:, 33] = 0x00
                f.write(rows.tobytes())
        paths.append(p)
    if sha_file(checkpoint) != checkpoint_hash:
        raise ValueError('model input changed during synthetic generation')
    return paths


def build(checkpoint: Path, tables: list[Path], output: Path, *, synthetic: bool) -> dict:
    """Full coverage only. Checkpoint SHA is a binding, not provenance proof."""
    if len(tables) != 8:
        raise ValueError('SOL11 requires all eight full tables, in order 2 heads 0..3 then order 3 heads 0..3')
    if not checkpoint.is_file():
        raise ValueError('checkpoint/model input must be an existing file')
    for j, (p, n) in enumerate(zip(tables, ROWS)):
        if p.stat().st_size != n * ROW_BYTES:
            raise ValueError(f'table {j} needs exactly {n} rows of {ROW_BYTES} bytes')
    manifest = output.with_name(output.name + '.json')
    if output.exists() or manifest.exists():
        raise FileExistsError('refusing to overwrite bank or metadata')
    checkpoint_hash = sha_file(checkpoint)
    h = hashlib.sha256()
    index = []
    lba = BASE_LBA
    with output.open('xb') as dst:
        for j, (path, n) in enumerate(zip(tables, ROWS)):
            sectors = (n + 3) // 4
            index.append(dict(table=j, order=2 if j < 4 else 3, head=j % 4,
                              rows=n, start_lba=lba, sectors=sectors,
                              source=str(path.resolve()), source_sha256=sha_file(path)))
            with path.open('rb') as src:
                for first in range(0, sectors, 2048):
                    ns = min(2048, sectors-first)
                    count = min(ns*4, n-first*4)
                    raw = src.read(count*ROW_BYTES)
                    if len(raw) != count*ROW_BYTES:
                        raise ValueError('source changed during packing')
                    source_rows = np.frombuffer(raw, dtype=np.uint8).reshape(count, ROW_BYTES)
                    scales = (source_rows[:,32].astype(np.uint16) << 8) | source_rows[:,33]
                    if np.any((scales & 0x8000) != 0) or np.any((scales & 0x7c00) == 0) or np.any((scales & 0x7c00) >= 0x3c00):
                        raise ValueError(f'table {j}: scale would be rewritten by guest sanitizer')
                    out = np.zeros((ns*4, 128), dtype=np.uint8)
                    out[:count, :ROW_BYTES] = source_rows
                    blob = out.tobytes()
                    dst.write(blob); h.update(blob)
                if src.read(1):
                    raise ValueError('source grew during packing')
            if sha_file(path) != index[-1]['source_sha256']:
                raise ValueError('source changed during packing')
            lba += sectors
    if sha_file(checkpoint) != checkpoint_hash:
        raise ValueError('model input changed during packing')
    meta = dict(schema='t64-sol11-sd-bank-v1', status='synthetic/untrained' if synthetic else 'supplied full rows; provenance not attested',
                checkpoint=str(checkpoint.resolve()), checkpoint_sha256=checkpoint_hash,
                bank_file=str(output.resolve()), sha256=h.hexdigest(), start_lba=BASE_LBA,
                last_lba=lba-1, sector_bytes=SECTOR, row_bytes=ROW_BYTES,
                slot_stride=128, rows_per_sector=SLOTS, tables=index,
                indexing='x5v6_engram_real.h x5r_row_index + x5r_lba',
                derivation=('PRNG seeded by model SHA; rows are not read from or trained in model' if synthetic
                            else 'input rows supplied externally; checkpoint-to-row provenance must be attested separately'))
    with manifest.open('x') as f:
        json.dump(meta, f, indent=2); f.write('\n')
    return meta

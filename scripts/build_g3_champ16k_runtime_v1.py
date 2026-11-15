#!/usr/bin/env python3
"""Prepare T-70 synthetic row and factor assets from a pinned x5v6 resident.

This is an asset adapter, not yet a ROM builder. It uses the existing NumPy
weight generator and kernel tile format; it never opens a console or cart.
Outputs are private and creation is exclusive so previous evidence survives.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.t64_quality.e2e_decoder_v1.blobfmt import unpack_tiles
from scripts.build_heldout_x5_pingpong_v3 import rand_mat

VOCAB, D, RANK = 16384, 512, 128
ROW_BYTES = D // 2 + (D // 64) * 2
PRIVATE = Path('/Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/runtime_binding')


def section(blob: bytes, index: int) -> bytes:
    if len(blob) < 64 or blob[:8] != b'T64X5R01' or struct.unpack_from('>I', blob, 8)[0] != 5:
        raise ValueError('expected pinned five-section resident ABI')
    off, size = struct.unpack_from('>II', blob, 16 + 8 * index)
    if off % 64 or off + size > len(blob):
        raise ValueError(f'invalid resident section {index}')
    return blob[off:off + size]


def packed_rows(codes: bytes, scales: bytes, d: int = D, vocab: int = VOCAB) -> bytes:
    if len(codes) != vocab * d // 2 or len(scales) != vocab * d // 256:
        raise ValueError('resident is not vocab x D i4/q15')
    c, s = unpack_tiles(codes, scales, vocab, d)
    nib = (c.astype(np.int16) + 8).astype(np.uint8)
    packed = nib[:, 0::2] | (nib[:, 1::2] << 4)
    out = np.empty((vocab, d // 2 + d // 32), dtype=np.uint8)
    out[:, :d // 2] = packed
    out[:, d // 2:] = np.repeat(s, 8, axis=0).astype('>u2').view(np.uint8).reshape(vocab, d // 32)
    return out.tobytes()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--resident', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--seed', type=int, default=20261019)
    a = ap.parse_args()
    output = a.output.resolve()
    if not output.is_relative_to(PRIVATE.resolve()):
        raise ValueError('output must be under the T-70 private runtime_binding directory')
    resident = a.resident.read_bytes()
    codes, scales = section(resident, 0), section(resident, 1)
    rows = packed_rows(codes, scales)
    # Distinct stream from the legacy weights; both factors are the actual
    # generated q15/i4 tiles, not a dense reconstruction or trained weights.
    rng = np.random.default_rng(a.seed + 70)
    ac, asc = rand_mat(rng, RANK, D, 0.5 / np.sqrt(D))
    bc, bsc = rand_mat(rng, VOCAB, RANK, 0.5 / np.sqrt(RANK))
    payloads = {'input_rows.bin': rows, 'head_a_codes.bin': ac, 'head_a_scales.bin': asc,
                'head_b_codes.bin': bc, 'head_b_scales.bin': bsc}
    output.mkdir(parents=True, exist_ok=False)
    for name, data in payloads.items():
        (output / name).write_bytes(data)
    manifest = {'schema': 't64-g3-runtime-assets-v1', 'status': 'UNCLEAN synthetic; asset-only, no ROM',
                'input_resident': str(a.resident), 'input_resident_sha256': sha(resident),
                'sources': {str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in (
                    Path(__file__).resolve(), ROOT / 'scripts/build_heldout_x5_pingpong_v3.py',
                    ROOT / 'experiments/t64_quality/e2e_decoder_v1/blobfmt.py')},
                'seed': a.seed, 'factor_seed': a.seed + 70,
                'input': {'rows': VOCAB, 'cols': D, 'row_bytes': ROW_BYTES,
                          'layout': '256 bytes i4 low-nibble first, then eight big-endian Q15 scales'},
                'head_a': {'rows': RANK, 'cols': D}, 'head_b': {'rows': VOCAB, 'cols': RANK},
                'factors_layout': 'pinned x5v6 column-group-major 8x64 tiles',
                'files': {name: {'bytes': len(data), 'sha256': sha(data)} for name, data in payloads.items()}}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'output': str(output), 'row_bytes': ROW_BYTES, 'files': len(payloads)}))


if __name__ == '__main__':
    main()

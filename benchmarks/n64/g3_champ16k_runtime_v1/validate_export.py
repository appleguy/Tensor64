#!/usr/bin/env python3
"""Validate a G3 runtime asset directory, not checkpoint-to-runtime equivalence.

manifest.json schema t64-g3-export-v1 has checkpoint_sha256, architecture_sha256,
context (128 or 256), and files: {basename: {bytes, sha256}}.  Required files
are the model binaries and sol11_bank.bin plus its packer sidecar
sol11_bank.bin.json. Prompts are application data, not model weights.  Hash
bindings detect changes, not whether an exporter actually derived the files
from the stated checkpoint. Physical extent and ROM-placement checks remain
build/session responsibilities.
"""
import argparse
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.x5v6_moe import validate_group
from scripts import build_heldout_x5_pingpong_v3 as base
from codesign.tools.sol11_sd_bank import architecture_geometry

def sizes(d=512, experts=10, vocab=16384):
    """Fixed ABI file sizes for model width d, expert count and vocab (D512/E10/16K = the shipped constants)."""
    return {'g3_rows.bin': vocab * (d // 2 + d // 32), 'z3_head.bin': 128 * d // 2 + 128 * d // 256 + vocab * 64 + vocab // 2,
            'g3_router.bin': 4 * (2 * d + 10 * experts * d), 'engram_kv_fused.bin': 2 * d * (512 // 2 + 512 // 256),  # K/V rows are D wide, input is the fixed 512-wide concat
            'engram_norms.bin': 2 * d * 4,
            'sol11_bank.bin': 429504512}


SIZES = sizes()
CORES = [f'x5v6_core_{i}.bin' for i in range(5)]
FILES = set(SIZES) | set(CORES) | {'x5_resident.bin', 'sol11_bank.bin.json'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(directory, checkpoint, architecture):
    manifest = json.loads((directory / 'manifest.json').read_text())
    require(manifest.get('schema') == 't64-g3-export-v1', 'manifest schema')
    require(manifest.get('context') in (128, 256), 'unsupported runtime context')
    for key, path in [('checkpoint_sha256', checkpoint), ('architecture_sha256', architecture)]:
        require(manifest.get(key) == sha(path), f'{key} mismatch')
    geometry = architecture_geometry(architecture)
    shared, expert = geometry['shared_ffn_hidden'], geometry['expert_ffn_hidden']
    d, experts = geometry['d_model'], geometry['num_experts']
    require((d, shared, expert) in ((512, 704, 640), (512, 448, 384), (640, 576, 512), (640, 576, 384)),
            'unsupported export geometry')
    base.set_d_model(d)  # validate_group sizes records from the module-wide width
    SZ = sizes(d, experts, geometry['vocab_size'])
    require(geometry['rows'] == [1179649] * 4 + [1966123] * 4, 'bank prime moduli')
    files = manifest.get('files')
    require(isinstance(files, dict) and set(files) == FILES, 'manifest file set')
    for name in sorted(FILES):
        path, record = directory / name, files[name]
        require(path.is_file() and not path.is_symlink(), f'{name}: missing or symlink')
        size = path.stat().st_size
        require(isinstance(record, dict) and record.get('bytes') == size, f'{name}: size')
        require(name not in SZ or size == SZ[name], f'{name}: ABI size')
        digest = record.get('sha256')
        require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest) and sha(path) == digest,
                f'{name}: SHA-256')
    # The resident retains only final norm and RoPE; layer norms and steps are in cores.
    resident = (directory / 'x5_resident.bin').read_bytes()
    require(len(resident) >= 64 and resident[:8] == b'T64X5R01' and
            struct.unpack_from('>I', resident, 8)[0] == 5, 'resident header')
    expected = [0, 0, 4 * d, manifest['context'] * 128, manifest['context'] * 128]
    end = 64
    for i, size in enumerate(expected):
        off, n = struct.unpack_from('>II', resident, 16 + 8 * i)
        require(off == (end + 63) // 64 * 64 and n == size and off + n <= len(resident),
                f'resident section {i}')
        end = off + n
    require(end == len(resident), 'resident trailing bytes')
    # Infer the fixed shared record size from an actual geometry; each width unit
    # contributes three matrices of 512 i4 values plus their Q15 tile scales.
    al = lambda n: (n + 63) // 64 * 64   # each code/scale section is 64-aligned (576x640 scales are 1440 B -> 1472)
    shared_bytes = 645 * d + 3 * (al(shared * d // 2) + al(shared * d // 256)) + 16 * d
    for name in CORES:
        records = validate_group((directory / name).read_bytes(), experts, expert)
        require(all(r['shared_bytes'] == shared_bytes for r in records), f'{name}: shared width')
    sidecar = json.loads((directory / 'sol11_bank.bin.json').read_text())
    require(sidecar.get('schema') == 't64-sol11-sd-bank-v1' and
            sidecar.get('checkpoint_sha256') == manifest['checkpoint_sha256'] and
            sidecar.get('architecture_sha256') == manifest['architecture_sha256'] and
            sidecar.get('sha256') == files['sol11_bank.bin']['sha256'] and
            sidecar.get('sector_bytes') == 512 and sidecar.get('row_bytes') == 34 and
            sidecar.get('slot_stride') == 34 and sidecar.get('rows_per_sector') == 15,
            'bank sidecar geometry or SHA binding')
    tables = sidecar.get('tables')
    require(isinstance(tables, list) and len(tables) == 8, 'bank table count')
    lba = 8192
    tail_offsets = []
    for i, t in enumerate(tables):
        rows = 1179649 if i < 4 else 1966123
        sectors = (rows + 14) // 15
        require((t.get('table'), t.get('order'), t.get('head'), t.get('rows'),
                 t.get('start_lba'), t.get('sectors')) ==
                (i, 2 + i // 4, i % 4, rows, lba, sectors), f'bank table {i}')
        require(isinstance(t.get('source_sha256'), str) and
                re.fullmatch('[0-9a-f]{64}', t['source_sha256']), f'bank source SHA {i}')
        tail_offsets.append(((lba - 8192 + sectors - 1) * 512, rows % 15))
        lba += sectors
    require(lba == 8192 + SIZES['sol11_bank.bin'] // 512, 'bank length')
    with (directory / 'sol11_bank.bin').open('rb') as bank:
        while chunk := bank.read(512 * 4096):
            require(not any(chunk[510::512]) and not any(chunk[511::512]), 'bank sector padding')
        for offset, used in tail_offsets:
            if used:
                bank.seek(offset + used * 34)
                require(not any(bank.read((15 - used) * 34)), 'bank table padding')
    return {'schema': manifest['schema'], 'context': manifest['context'],
            'shared_ffn_hidden': shared, 'expert_ffn_hidden': expert,
            'result': 'structural/hash checks passed; provenance and numerical equivalence not established'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--architecture', type=Path, required=True)
    a = p.parse_args()
    try:
        print(json.dumps(validate(a.directory, a.checkpoint, a.architecture)))
    except (ValueError, OSError, KeyError, TypeError, struct.error) as e:
        p.exit(1, f'export validation failed: {e}\n')


if __name__ == '__main__':
    main()

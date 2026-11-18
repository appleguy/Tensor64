#!/usr/bin/env python3
"""Read-only tokenizer and RDRAM inventory for the retained Falcon W8 SD bank.

This decodes the source contract at 440b13f84. It does not build an image,
move tables, read a live device, accept a capture, or certify memory fit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct

from falcon_fixed_costs import read_elf

SECTOR = 512
HEADER = struct.Struct('>8s26I')
SLAB_BYTES = 1696 * 16 * 36
RDRAM_BYTES = 8 << 20
CONTEXT = 64
PIECE_CAP = 48
PARAM_BYTES = (24 * (1024 + 896 * 5 + 3 * 24) + 512) * 4
DIRECTORY_ENTRY = struct.Struct('>8I')
PROMPT_RECORD = 48 + 4 + 4 * CONTEXT


def align(n: int, alignment: int) -> int:
    return (n + alignment - 1) // alignment * alignment


def sectors(offset: int, size: int) -> int:
    return align(offset % SECTOR + size, SECTOR) // SECTOR


def token_table_stats(table: bytes, offset: int, vocab: int) -> dict:
    if vocab <= 0:
        raise ValueError('empty vocabulary')
    pool_offset = 8 + (vocab + 1) * 4
    if len(table) < pool_offset:
        raise ValueError('short token table')
    header_vocab, pool_bytes = struct.unpack_from('>II', table)
    if header_vocab != vocab or len(table) != pool_offset + pool_bytes:
        raise ValueError('token table header/extent mismatch')
    offsets = struct.unpack_from(f'>{vocab + 1}I', table, 8)
    if offsets[0] != 0 or offsets[-1] != pool_bytes:
        raise ValueError('token offsets do not cover pool')
    lengths = [b - a for a, b in zip(offsets, offsets[1:])]
    if any(n < 0 for n in lengths):
        raise ValueError('descending token offsets')
    requests = []
    for i, n in enumerate(lengths):
        raw_sectors = sectors(offset + 8 + i * 4, 8)
        if 0 < n <= PIECE_CAP:
            raw_sectors += sectors(offset + pool_offset + offsets[i], align(n, 16))
        requests.append(raw_sectors)
    return {
        'bank_offset': offset, 'asset_bytes': len(table),
        'asset_sha256': hashlib.sha256(table).hexdigest(),
        'offset_words_bytes': (vocab + 1) * 4, 'pool_bytes': pool_bytes,
        'empty_pieces': lengths.count(0), 'largest_piece_bytes': max(lengths),
        'pieces_larger_than_display_cap': sum(n > PIECE_CAP for n in lengths),
        'max_raw_sector_bytes_per_displayed_piece': max(requests) * SECTOR,
    }


def inspect_bank(bank: bytes, expected_sha256: str) -> dict:
    if hashlib.sha256(bank).hexdigest() != expected_sha256:
        raise ValueError('bank digest mismatch')
    if len(bank) < 256:
        raise ValueError('short T64FHW01 bank')
    magic, *h = HEADER.unpack_from(bank)
    version, total, vocab, dim = h[:4]
    token_offset, token_len, prompt_offset, prompt_count = h[14:18]
    if ((magic, version, vocab, dim, h[9]) != (b'T64FHW01', 1, 32768, 512, 32)
            or not 256 <= total <= len(bank) or len(bank) != align(total, SECTOR)
            or any(bank[total:])):
        raise ValueError('unexpected Falcon W8 bank geometry/padding')
    directory, count, params = h[11:14]
    if not (count == 217 and 256 <= directory
            and directory + count * DIRECTORY_ENTRY.size <= params
            and params + PARAM_BYTES <= token_offset < token_offset + token_len <= prompt_offset
            and 0 < prompt_count <= 16):
        raise ValueError('bank metadata extents overlap or are malformed')
    prompt_end = prompt_offset + prompt_count * PROMPT_RECORD
    for i in range(count):
        _, _, _, slabs, first, size, _, _ = DIRECTORY_ENTRY.unpack_from(
            bank, directory + i * DIRECTORY_ENTRY.size)
        if not (slabs > 0 and size > 0 and prompt_end <= first < first + slabs * size <= total):
            raise ValueError('prompt and matrix extents overlap or exceed the bank')
    table = bank[token_offset:token_offset + token_len]
    prompt_lengths = [struct.unpack_from('>I', bank, prompt_offset + i * PROMPT_RECORD + 48)[0]
                      for i in range(prompt_count)]
    if not all(0 < n < CONTEXT for n in prompt_lengths):
        raise ValueError('prompt length outside candidate context')
    return {'bank_sha256': expected_sha256, 'prompt_lengths': prompt_lengths,
            'tokenizer': token_table_stats(table, token_offset, vocab)}


def prompt_work_bytes(p: int) -> int:
    """Minimum rounded requests; excludes allocator headers, growth and peaks."""
    if not 1 <= p <= CONTEXT:
        raise ValueError('invalid prefill allocation size')
    factors = (768 * 2, 24 * 4, 4, 512 * 4, 512 * 4, 128 * 4, 128 * 4, 1696 * 4)
    return sum(align(p * stride, 16) for stride in factors)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bank', type=Path, required=True)
    ap.add_argument('--sha256', required=True)
    ap.add_argument('--elf', type=Path, required=True)
    args = ap.parse_args()
    result = inspect_bank(args.bank.read_bytes(), args.sha256)
    result['evidence'] = 'STATIC_INVENTORY_ONLY'
    result['elf_sha256'] = hashlib.sha256(args.elf.read_bytes()).hexdigest()
    result['linked_components'], _ = read_elf(args.elf)
    result['source_rdram_sizes'] = {
        'slab_bytes': SLAB_BYTES, 'slab_start': 0x80000000 + RDRAM_BYTES - SLAB_BYTES,
        'fp32_mamba_state': 24 * 24 * 32 * 64 * 4,
        'fp32_conv_state': 24 * 896 * 3 * 4, 'fp16_kv': 24 * 2 * CONTEXT * 128 * 2,
        'kv_scale_allocation': 24 * 2 * CONTEXT * 2 * 4,
        'prompt_work_extra_bytes_vs_p1': {
            p: prompt_work_bytes(p) - prompt_work_bytes(1) for p in (max(result['prompt_lengths']), 24)
        },
    }
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

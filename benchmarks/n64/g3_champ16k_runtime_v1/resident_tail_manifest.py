#!/usr/bin/env python3
"""Describe exact G3 norm/step suffixes for a future resident-tail DMA ABI.

This is an offline analysis only: it does not change the ROM or runtime DMA.
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path

SHARED_BYTES = 883328
TAIL_BYTES = 8192
VECTOR_BYTES = 2048


def describe_group(blob, group):
    if not 0 <= group < 5 or len(blob) < 64 or blob[:8] != b'T64MOE01':
        raise ValueError('invalid G3 group or header')
    layers, experts = struct.unpack_from('>II', blob, 8)
    if layers != 2 or experts != 10:
        raise ValueError('expected two layers and ten experts')
    entries = []
    previous_end = 64
    for local in range(2):
        off, size, expert_off, expert_size = struct.unpack_from('>IIII', blob, 16 + local * 16)
        if (off | size | expert_off | expert_size) & 63:
            raise ValueError('unaligned record')
        if size != SHARED_BYTES or expert_size != 495360 or expert_off != off + size:
            raise ValueError('unexpected G3 record geometry')
        if off < previous_end or expert_off + experts * expert_size > len(blob):
            raise ValueError('overlapping or truncated records')
        previous_end = expert_off + experts * expert_size
        tail_off = off + size - TAIL_BYTES
        vectors = []
        for i, name in enumerate(('attn_norm', 'ffn_norm', 'step_0', 'step_1')):
            start = tail_off + i * VECTOR_BYTES
            vectors.append({'name': name, 'offset': start, 'bytes': VECTOR_BYTES,
                            'sha256': hashlib.sha256(blob[start:start + VECTOR_BYTES]).hexdigest(),
                            'model_index': group * 2 + local if i < 2 else group * 4 + local + (i - 2) * 2})
        entries.append({'layer': group * 2 + local, 'shared_offset': off,
                        'shared_bytes': size, 'candidate_dma_bytes': size - TAIL_BYTES,
                        'tail_offset': tail_off, 'tail_bytes': TAIL_BYTES, 'vectors': vectors})
    if previous_end != len(blob):
        raise ValueError('unexpected trailing group data')
    return {'group': group, 'source_sha256': hashlib.sha256(blob).hexdigest(), 'layers': entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='directory containing x5v6_core_0.bin through x5v6_core_4.bin')
    args = parser.parse_args()
    groups = [describe_group((args.directory / f'x5v6_core_{i}.bin').read_bytes(), i) for i in range(5)]
    print(json.dumps({'schema': 'g3-resident-tail-candidates-v1', 'groups': groups,
                      'candidate_tail_bytes': 10 * TAIL_BYTES,
                      'actual_omitted_pi_bytes': 0,
                      'status': 'offline candidate; runtime integration and physical measurement required'}, indent=2))


if __name__ == '__main__':
    main()

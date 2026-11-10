#!/usr/bin/env python3
"""Inspect exact packed shared-layer suffixes; this does not change DMA or measure savings."""
import argparse
import hashlib
import json
import struct
from pathlib import Path


def align(n):
    return (n + 63) & ~63


def inspect(blob, width, loops, pad=0):
    if width <= 0 or width % 64 or loops <= 0 or pad < 0 or pad % 64:
        raise ValueError('invalid width, loops or padding')
    if len(blob) < 64 or blob[:8] not in (b'T64MOE01', b'T64X5G02'):
        raise ValueError('unsupported core header')
    layers, experts = struct.unpack_from('>II', blob, 8)
    if layers != 2 or (blob[:8] == b'T64MOE01' and not experts):
        raise ValueError('unsupported layer/expert count')
    moe = blob[:8] == b'T64MOE01'
    shapes = [(512, 512), (128, 512), (128, 512), (512, 512),
              (width, 512), (width, 512), (512, width)]
    offset = 0
    matrices = []
    for k, (rows, cols) in enumerate(shapes):
        if k in (5, 6):
            offset += pad
        code_start = offset
        offset = align(offset + rows * cols // 2)
        scale_start = offset
        offset = align(offset + (rows // 8) * ((cols + 63) // 64) * 2)
        matrices.append((code_start, scale_start, offset))
    cpu_offset = offset
    end = cpu_offset + (2 + loops) * 512 * 4
    regions = []
    occupied = []
    for layer in range(layers):
        pos = 16 + layer * (16 if moe else 8)
        start, size = struct.unpack_from('>II', blob, pos)
        if start < 64 or start % 64 or size % 64 or size != end or start + size > len(blob):
            raise ValueError('record size, alignment or range disagrees with shape')
        occupied.append((start, start + size))
        if moe:
            expert_start, expert_size = struct.unpack_from('>II', blob, pos + 8)
            if expert_start != start + size or not expert_size or expert_size % 64 or expert_start + experts * expert_size > len(blob):
                raise ValueError('invalid expert extent')
            occupied.append((expert_start, expert_start + experts * expert_size))
        tail = blob[start + cpu_offset:start + end]
        regions.append({'layer': layer, 'record_offset': start, 'record_bytes': size,
                        'matrix_end': cpu_offset, 'norm_step_offset': start + cpu_offset,
                        'norm_step_bytes': len(tail), 'norm_step_sha256': hashlib.sha256(tail).hexdigest(),
                        'wd_codes_offset': start + matrices[-1][0],
                        'wd_scales_offset': start + matrices[-1][1],
                        'shared_suffix_end': start + cpu_offset})
    occupied.sort()
    if any(a[1] > b[0] for a, b in zip(occupied, occupied[1:])):
        raise ValueError('overlapping records')
    return {'schema': 'g3-resident-manifest-v1', 'file_sha256': hashlib.sha256(blob).hexdigest(),
            'width': width, 'loops': loops, 'ffn_data_pad': pad, 'layers': regions,
            'physical_bytes_omitted': None,
            'note': 'Candidate ranges only; runtime DMA and initialization are unchanged.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('core', type=Path)
    p.add_argument('--width', type=int, required=True)
    p.add_argument('--loops', type=int, required=True)
    p.add_argument('--pad', type=int, default=0)
    a = p.parse_args()
    print(json.dumps(inspect(a.core.read_bytes(), a.width, a.loops, a.pad), indent=2))


if __name__ == '__main__':
    main()

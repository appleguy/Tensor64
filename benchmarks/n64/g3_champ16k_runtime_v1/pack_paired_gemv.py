"""Packer for the centered two-row RSP GEMV tile layout.

Scales and output order are unchanged. The legacy input is K-group-major,
then eight-row groups, with sixteen BE words per group. Output is still
K-group-major, then 32-row tiles, but packs paired rows by input column.
"""
import numpy as np


def pack_matrix(codes, rows, cols):
    if rows <= 0 or rows % 32 or cols <= 0 or cols % 64:
        raise ValueError('paired GEMV needs rows divisible by 32 and columns by 64')
    if len(codes) != rows * cols // 2:
        raise ValueError('invalid GEMV code byte count')
    g, t = cols // 64, rows // 32
    data = np.frombuffer(codes, np.uint8).reshape(g, t, 4, 16, 8, 2)
    words = (data[..., 0].astype(np.uint16) << 8) | data[..., 1]
    out = np.empty((g, t, 2, 64, 8), dtype=np.uint8)
    for part in range(2):
        for n in range(4):
            low = (words[:, :, part * 2] >> (4 * n)) & 15
            high = (words[:, :, part * 2 + 1] >> (4 * n)) & 15
            out[:, :, part, n::4, :] = ((high ^ 8) << 4) | low
    return out.tobytes()


def pack_core(blob, shapes, experts, expert_width, moe):
    """Repack code spans of one MoE group, retaining all offsets/scales."""
    entries = moe.validate_group(blob, experts, expert_width)
    out = bytearray(blob)
    def align(n): return (n + 63) & ~63
    def matrices(start, shape_list):
        pos = start
        for rows, cols in shape_list:
            size = rows * cols // 2
            out[pos:pos + size] = pack_matrix(blob[pos:pos + size], rows, cols)
            pos = align(pos + size)
            pos = align(pos + (rows // 8) * (cols // 64) * 2)
        return pos
    for ent in entries:
        end = matrices(ent['shared_off'], list(shapes.values()))
        if end > ent['shared_off'] + ent['shared_bytes']:
            raise ValueError('shared matrix spans exceed record')
        for e in range(experts):
            start = ent['expert_off'] + e * ent['expert_bytes']
            d = shapes['wg'][1]
            shape_list = [(expert_width, d), (expert_width, d), (d, expert_width)]
            if matrices(start, shape_list) != start + ent['expert_bytes']:
                raise ValueError('expert matrix spans disagree with record size')
    return bytes(out)

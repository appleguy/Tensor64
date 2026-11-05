"""HOST candidate: selected rows from 8x64 INT4 / big-endian Q0.15 tiles.

Validates every touched tile, including its seven unselected rows. Untouched
tiles are not validated. This is not an RSP implementation or frozen ABI.
"""
import struct


def lookup(blob, rows, cols, ids):
    if (not isinstance(rows, int) or isinstance(rows, bool) or rows <= 0 or rows % 8
            or not isinstance(cols, int) or isinstance(cols, bool) or cols <= 0 or cols % 64):
        raise ValueError('unsupported shape')
    if not isinstance(blob, bytes) or len(blob) != rows * cols // 2 + (rows // 8) * (cols // 64) * 2:
        raise ValueError('invalid blob')
    if not ids or any(not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= rows for i in ids):
        raise ValueError('invalid token IDs')
    blocks = rows // 8
    code_len = rows * cols // 2
    cache = {}
    for block in {i // 8 for i in ids}:
        for group in range(cols // 64):
            tile = group * blocks + block
            scale = int.from_bytes(blob[code_len + 2 * tile:code_len + 2 * tile + 2], 'big', signed=True)
            if scale < 0:
                raise ValueError('negative scale')
            base = tile * 256
            if scale == 0 and any(b != 0x88 for b in blob[base:base + 256]):
                raise ValueError('nonzero code with zero scale')
            cache[(block, group)] = (base, scale)
    output = []
    for token in ids:
        row = []
        for group in range(cols // 64):
            base, scale = cache[(token // 8, group)]
            for col in range(64):
                p = base + (col // 4) * 16 + (token % 8) * 2
                word = int.from_bytes(blob[p:p + 2], 'big')
                code = ((word >> (4 * (col % 4))) & 15) - 8
                row.append(struct.unpack('>I', struct.pack('>f', code * scale / 32768.0))[0])
        output.append(row)
    return output


def input_embedding(state, step, identity):
    if step is not None or identity is not None or state.get('head_tied_input', False):
        raise ValueError('unsupported input boundary')
    values = lookup(state['embedding_blob'], state['embedding_rows'],
                    state['embedding_cols'], state['input_ids'])
    return {**state, 'hidden_bits': values, 'e0_bits': [row[:] for row in values]}

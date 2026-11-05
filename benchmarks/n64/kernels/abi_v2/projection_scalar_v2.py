"""Independent HOST scalar projection candidate; not an RSP oracle.

Codes are tiled by group, row block, four-column word, then row.
Partial groups require a width divisible by four. Scales are big-endian Q15.
"""
def scores(rows, cols, codes, scales, activation):
    if rows <= 0 or rows % 8 or cols <= 0 or cols % 4:
        raise ValueError('unsupported shape')
    groups = (cols + 63) // 64
    if len(codes) != rows * cols // 2 or len(scales) != groups * (rows // 8) * 2 or len(activation) != cols:
        raise ValueError('invalid storage length')
    result = []
    for row in range(rows):
        acc = 0
        for g in range(groups):
            width = min(64, cols - 64 * g)
            block_bytes = width * 4
            base = (g * 64 * rows // 2) + (row // 8) * block_bytes
            scale_index = (g * (rows // 8) + row // 8) * 2
            scale = int.from_bytes(scales[scale_index:scale_index + 2], 'big')
            if scale > 32767:
                raise ValueError('invalid scale')
            dot = 0
            for j in range(width):
                p = base + (j // 4) * 16 + (row % 8) * 2
                word = int.from_bytes(codes[p:p + 2], 'big')
                dot += (((word >> ((j % 4) * 4)) & 15) - 8) * int(activation[64 * g + j])
            acc += (dot * scale) // 512
        if not -(1 << 31) <= acc < (1 << 31):
            raise OverflowError('accumulator')
        result.append(acc)
    return result

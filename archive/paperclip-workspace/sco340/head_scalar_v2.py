"""HOST scalar specification for a padded Q0.15 packed final-head stage.

This independently decodes bytes; it is not an RSP execution model.
Requires round-to-nearest binary32 and complete 64-column storage groups.
"""
import math
import numpy as np


def head(rows, cols, codes, scales, activation, activation_scale):
    if rows <= 0 or rows % 8 or cols <= 0 or cols % 64:
        raise ValueError('unsupported dimensions')
    if len(codes) != rows * cols // 2 or len(scales) != rows * (cols // 64) // 4 or len(activation) != cols:
        raise ValueError('invalid storage length')
    scale = np.float32(activation_scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('invalid activation scale')
    scores = []
    for row in range(rows):
        total = 0
        for group in range(cols // 64):
            tile = group * (rows // 8) + row // 8
            tile_scale = int.from_bytes(scales[2 * tile:2 * tile + 2], 'big')
            if tile_scale > 32767:
                raise ValueError('invalid tile scale')
            dot = 0
            for j in range(64):
                offset = tile * 256 + (j // 4) * 16 + (row % 8) * 2
                word = int.from_bytes(codes[offset:offset + 2], 'big')
                weight = ((word >> (4 * (j % 4))) & 15) - 8
                dot += weight * int(activation[group * 64 + j])
            total += (dot * tile_scale) // 512
        if not -(2**31) <= total < 2**31:
            raise OverflowError('Q6 accumulator')
        scores.append(total)
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        factor = np.float32(scale / np.float32(64))
        logits = [np.float32(np.float32(score) * factor) for score in scores]
    if not all(math.isfinite(float(x)) for x in logits):
        raise OverflowError('nonfinite epilogue')
    logits = [np.float32(0) if x == 0 else x for x in logits]
    return scores, logits, max(range(rows), key=lambda i: (logits[i], -i))

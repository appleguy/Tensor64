#!/usr/bin/env python3
"""First-pass blocks from the 8-bit output rows: the top two bits, one int8 scale
for 16 values of a row and one int16 factor for each row and 256 columns.

The kernel reads a value as about (16 top - 24.5) * scale * factor. pack4() is
t64-kernels' top_bits_head.pack_top with four tiles a block in place of six."""
import numpy as np

ROWS, WIDTH, CHUNK = 36864, 512, 256
PACKET = 41984                      # 256 rows, 16 blocks of four 656-byte tiles
FIT = np.arange(0.55, 1.5001, 0.05)     # candidate steps, in units of |max| / 24


def pack4(top, scale, m):
    """top (n,16,512) in 0..3, scale (n,16,32), m (n,16,2) -> (n, 2624) bytes."""
    n = len(top)
    top = top.astype(np.uint8).copy()
    top[:, 8:, 1::2] ^= 2
    out = np.zeros((n, 4, 656), np.uint8)
    for t in range(4):
        w = top[:, :, 128 * t:128 * t + 128].reshape(n, 16, 32, 4)
        pair = w[..., 0::2] | w[..., 1::2] << 2
        line = np.zeros((n, 513), np.uint8)
        at = 16 * np.arange(32)
        for i in range(8):
            line[:, at + 2 * i] |= pair[:, 8 + i, :, 0] << 4
            line[:, at + 2 * i + 1] |= pair[:, i, :, 0] | pair[:, 8 + i, :, 1] << 4
            line[:, at + 2 * i + 2] |= pair[:, i, :, 1]
        factor = m[:, 8 * (t % 2):8 * (t % 2) + 8, t // 2] & 0xffff
        out[:, t, :513] = line
        out[:, t, 512] |= (factor[:, 7] & 0xf0).astype(np.uint8)
        out[:, t, 513:528:2] = factor >> 8
        out[:, t, 514:528:2] = factor[:, :7] & 255
        out[:, t, 528:] = scale[:, :, 8 * t:8 * t + 8].transpose(0, 2, 1).reshape(n, 128).view(np.uint8)
    return out.reshape(n, 4 * 656)


def quantize(codes, scales):
    """int8 rows (R,512) with one float scale a row -> top, group scales, factors, the two factors' units."""
    rows = len(codes)
    top = np.zeros((rows, 32, 16), np.uint8)
    step = np.zeros((rows, 32))
    s8 = np.zeros((rows, 32), np.int8)
    unit = np.zeros((rows, 2))
    for at in range(0, rows, 4096):
        c = codes[at:at + 4096].reshape(-1, 32, 16).astype(np.float32)
        peak = np.maximum(np.abs(c).max(2), 1)
        best = np.full(c.shape[:2], np.inf)
        for k in FIT:
            sh = (peak * np.float32(k / 24))[..., None]
            q = np.clip(np.rint((c / sh + 24.5) / 16), 0, 3)
            error = (((16 * q - 24.5) * sh - c) ** 2).sum(2)
            better = error < best
            best = np.where(better, error, best)
            step[at:at + 4096] = np.where(better, sh[..., 0], step[at:at + 4096])
        h = step[at:at + 4096].reshape(-1, 2, 16).max(2) / 127
        unit[at:at + 4096] = h
        g = np.clip(np.rint(step[at:at + 4096] / np.repeat(h, 16, axis=1)), 1, 127)
        s8[at:at + 4096] = g.astype(np.int8)
        sh = (g * np.repeat(h, 16, axis=1)).astype(np.float32)[..., None]
        top[at:at + 4096] = np.clip(np.rint((c / sh + 24.5) / 16), 0, 3).astype(np.uint8)
    value = unit * scales.astype(np.float64)[:, None]
    m = np.rint(value * (32000 / value.max())).astype(np.int64)
    # The low four bits of every eighth row's factor are weight bits in the packet.
    m[7::8] &= ~15
    return top.reshape(rows, WIDTH), s8, m, unit


def pack(codes, scales):
    """-> (144, 41984) bytes, one block for 256 rows."""
    top, s8, m, _ = quantize(codes, scales)
    return pack4(top.reshape(-1, 16, WIDTH), s8.reshape(-1, 16, 32),
                 m.reshape(-1, 16, 2)).reshape(-1, PACKET)


def read_rows(path, order="<"):
    """The out_i8 rows and their scales from a fixed file."""
    data = np.memmap(path, np.uint8, "r")
    u32 = lambda at: int(np.frombuffer(data[at:at + 4].tobytes(), order + "u4")[0])
    codes, scales = [], []
    for c in range(ROWS // CHUNK):
        at = u32(512 + 32 * (148 + c) + 20) * 512
        codes.append(np.frombuffer(data[at:at + CHUNK * WIDTH].tobytes(), np.int8).reshape(CHUNK, WIDTH))
        at += CHUNK * WIDTH
        scales.append(np.frombuffer(data[at:at + CHUNK * 4].tobytes(), order + "f4"))
    return np.concatenate(codes), np.concatenate(scales).astype(np.float32)


if __name__ == "__main__":
    import sys
    pack(*read_rows(sys.argv[1])).tofile(sys.argv[2])

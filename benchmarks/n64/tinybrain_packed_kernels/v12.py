"""V6R card-order Q8_0 bands. Keep the SD slot, send only the prefix via PI."""
import numpy as np

SLOT, PI, TILE, HEADER = 52224, 51472, 2144, 2144
OFFSETS = (6144, 5120, 4096, 3072, 2048)


def tiles(band):
    b = np.frombuffer(band, 'u1')
    if b.size not in (PI, SLOT):
        raise ValueError("incomplete V12 band")
    return np.concatenate((b[:HEADER], b[HEADER+16:PI])).reshape(24, TILE)


def pack(v6r):
    """One interleaved band from v8_value_v6r.pack_band, returned without padding."""
    old = np.frombuffer(v6r, 'u1').reshape(24, 2176)
    h = old[:, 2048:].view('<u2').reshape(24, 2, 4, 8).astype('i4')
    base = int(h.min())
    d = h - base
    if base < 3072 or h.max() >= 8192 or d.max() >= 4096:
        raise ValueError("V half outside the integer ladder or 12-bit span")
    out = np.empty((24, TILE), 'u1')
    out[:, :2048] = old[:, :2048]
    p = out[:, 2048:].reshape(24, 2, 6, 8)
    p[:, :, :2] = ((d[:, :, ::2] & 15) << 4) | (d[:, :, 1::2] & 15)
    p[:, :, 2:] = d[:, :, [0, 2, 1, 3]] >> 4
    header = np.array([4096, 16, *(base - k for k in OFFSETS), 256], '>i2')
    return out[0].tobytes() + header.tobytes() + out[1:].tobytes()


def decode(band):
    """Host reader. Return unchanged signed codes, half bits and exact scale * 2**22."""
    t = tiles(band)
    k = np.frombuffer(band, '>i2', 8, HEADER).astype('i4')
    p = t[:, 2048:].reshape(24, 2, 6, 8).astype('i4')
    d = np.empty((24, 2, 4, 8), 'i4')
    d[:, :, ::2] = 16 * p[:, :, 2:4] + (p[:, :, :2] >> 4)
    d[:, :, 1::2] = 16 * p[:, :, 4:] + (p[:, :, :2] & 15)
    d = d.reshape(24, 8, 8)
    m = d + k[2]
    for bias in k[3:7]:
        m = np.maximum(np.clip(m * 2, -32768, 32767), d + bias)
    return t[:, :2048].view('i1').reshape(24, 8, 32, 8), d + k[2] + 6144, m


def sums(band, x, alpha):
    """Match the two four-group truncations in each tile, including negative dots."""
    w, _, m = decode(band)
    dot = np.einsum('srgcl,sgc->srgl', w.reshape(3,8,8,32,8),
                    np.asarray(x, 'i8').reshape(3,8,32))
    prod = dot * m.reshape(dot.shape) * np.asarray(alpha, 'i8').reshape(3,1,8,1)
    return (((prod >> 8).reshape(3,8,2,4,8).sum(3) >> 16).sum((0,2))).reshape(64)

"""Shared float32-exact primitives + packed-weights reader for the body oracles (attention, FFN/MoE, Engram).
Written from the C kernel contract (norm_quant.c, gemv_i4.c, t64_kernels.h) -- never imports it. All float ops are
single float32 operations (no fused multiply-add, no reassociation); sums are sequential like the C loops."""
import numpy as np
import oracle as o
F = np.float32

def seq_sum(x):
    """Left-to-right float32 sum (C `s += x[i]`); np.add.reduce is pairwise, cumsum is sequential."""
    return np.cumsum(np.asarray(x, F), dtype=F)[-1] if len(x) else F(0)

def expf(x):
    """Deterministic decoder exp (t64_expf): clamp, base-2 split, degree-7 Horner, scale by 2^n. Works on float32 arrays."""
    x = np.asarray(x, F)
    lo = x < F(-86); x = np.minimum(x, F(87))
    y = x * F(float.fromhex('0x1.715476p+0'))
    n = np.rint(y).astype(np.int32)
    r = (y - n.astype(F)) * F(float.fromhex('0x1.62e43p-1'))
    p = np.full_like(r, F(float.fromhex('0x1.a01a02p-13')))
    for c in ('0x1.6c16c2p-10', '0x1.111112p-7', '0x1.555556p-5', '0x1.555556p-3', '0x1.0p-1', '0x1.0p+0', '0x1.0p+0'):
        p = p * r + F(float.fromhex(c))          # two separately rounded float32 ops (C built with -ffp-contract=off)
    scale = ((n + 127).astype(np.uint32) << 23).view(F)
    return np.where(lo, F(0), p * scale).astype(F)

def norm_quant(x, gamma):
    """t64_norm_quant: sequential sum of squares, inv=1/sqrtf(s/d+1e-6), y=(x*inv)*gamma, 13-bit quant via reciprocal+RNE."""
    x = np.asarray(x, F)
    s = seq_sum(x * x)
    inv = F(1) / np.sqrt(F(s / F(len(x))) + F(1e-6))
    y = (x * F(inv)) * np.asarray(gamma, F)
    amax = max(F(np.max(np.abs(y))), F(1e-8))
    scale = F(amax / F(8191)); inv_s = F(F(1) / scale)
    return np.clip(o.rne(y * inv_s), -8191, 8191).astype(np.int16), scale

def gemv_f32(w, s, act, scale):
    """Packed-i4 GEMV epilogue: float(q6) * (scale/64)."""
    return o.gemv_q6(w, s, act).astype(F) * F(scale / F(64))

class Weights:
    """T64E2E01 weights_full.bin reader: layer-major 7 matrices (WQ WK WV WO WG WU WD), emb, then six float32 arrays."""
    ROWS = (512, 128, 128, 512, 704, 704, 512); COLS = (512, 512, 512, 512, 512, 512, 704)
    def __init__(self, blob, layers=10, ffn=704, ctx=256):
        be32 = lambda p: int.from_bytes(blob[p:p + 4], 'big')
        if blob[:8] != b'T64E2E01': raise ValueError('magic')
        n = be32(8); ent = [(be32(16 + 8 * i), be32(20 + 8 * i)) for i in range(n)]
        if n != layers * 14 + 2 + 6: raise ValueError('entry count')
        get = lambda i: blob[ent[i][0]:ent[i][0] + ent[i][1]]
        self.w = [[o.decode_tiles(get(2 * (l * 7 + k)), get(2 * (l * 7 + k) + 1), self.ROWS[k], self.COLS[k]) for k in range(7)] for l in range(layers)]
        e = layers * 14 + 2
        fl = lambda i: np.frombuffer(get(i), '>f4').astype(F)
        self.attn_norm = fl(e).reshape(layers, 512); self.ffn_norm = fl(e + 1).reshape(layers, 512); self.final_norm = fl(e + 2)
        self.step_embed = fl(e + 3).reshape(-1, 512); self.rope_cos = fl(e + 4).reshape(ctx, 32); self.rope_sin = fl(e + 5).reshape(ctx, 32)

def input_row(rows_blob, token):
    """g3_rows.bin 272-byte row: 256 B nibbles (low nibble = even column), then 8 BE q0.15 scales -> float32 x."""
    row = np.frombuffer(rows_blob, np.uint8, 272, token * 272)
    b = row[:256]; codes = np.empty(512, np.int16); codes[0::2] = (b & 15).astype(np.int16) - 8; codes[1::2] = (b >> 4).astype(np.int16) - 8
    sc = row[256:].view('>u2').astype(F)
    return codes.astype(F) * np.repeat(sc / F(32768), 64)

"""Oracle body slice t-train.17.4: shared FFN, trained top-1 MoE router, routed expert FFN, mix. numpy only,
float32 op order per the C spec (no FMA, sequential sums). Reuses oracle.py (tile decode, act quant, q6 GEMV).
No imports from the exporter, trainer or C sources. Shapes: D=512, shared F=704, expert F=640, 10 layers x 10 experts."""
import struct
import numpy as np
from oracle import F, decode_tiles, rmsnorm_quant, quantize_act, gemv_q6, q6_to_f

D, SF, EF, NL, NE = 512, 704, 640, 10, 10
MROWS = [512, 128, 128, 512, SF, SF, 512]
MCOLS = [512, 512, 512, 512, 512, 512, SF]
WQ, WK, WV, WO, WG, WU, WD = range(7)


def _x(h): return F(float.fromhex(h))
_K = [_x('0x1.a01a02p-13'), _x('0x1.6c16c2p-10'), _x('0x1.111112p-7'), _x('0x1.555556p-5'), _x('0x1.555556p-3'), _x('0x1.0p-1'), F(1), F(1)]
_LOG2E, _LN2 = _x('0x1.715476p+0'), _x('0x1.62e43p-1')


def expf(x):
    """Deterministic decoder exp (range-reduce + degree-7 Horner, separate mul/add), elementwise float32."""
    x = np.asarray(x, F); lo = x < F(-86)
    x = np.minimum(x, F(87))
    y = x * _LOG2E
    n = np.rint(y).astype(np.int32)
    r = (y - n.astype(F)) * _LN2
    p = np.full_like(x, _K[0])
    for k in _K[1:]:
        p = p * r + k
    scale = ((n + 127).astype(np.uint32) << 23).view(F)
    return np.where(lo, F(0), p * scale).astype(F)


def swiglu(gate, up):
    g = np.asarray(gate, F); na = np.minimum(-g, F(87))
    return ((g / (F(1) + expf(na))) * np.asarray(up, F)).astype(F)


def _be(b, dt='>f4'): return np.frombuffer(b, dt).astype(F)


class Blob:
    """weights_full.bin (T64E2E01): per layer 7x(codes,scales), emb(2), then float tables (BE)."""
    def __init__(self, path):
        self.b = open(path, 'rb').read()
        assert self.b[:8] == b'T64E2E01'
        n = struct.unpack('>I', self.b[8:12])[0]
        self.ent = [struct.unpack('>II', self.b[16 + 8 * i:24 + 8 * i]) for i in range(n)]
        self.cache = {}

    def raw(self, i): o, s = self.ent[i]; return self.b[o:o + s]

    def mat(self, layer, k):
        key = (layer, k)
        if key not in self.cache:
            e = (layer * 7 + k) * 2
            self.cache[key] = decode_tiles(self.raw(e), self.raw(e + 1), MROWS[k], MCOLS[k])
        return self.cache[key]

    def ffn_norm(self, layer):
        e = NL * 14 + 2 + 1                    # after emb; tables: attn_norm, ffn_norm, ...
        return _be(self.raw(e))[layer * D:(layer + 1) * D]


class Experts:
    """moe_experts.bin (T64MOEH1): [layer][expert] records of gate,up,down (codes,scales each 64B aligned)."""
    def __init__(self, path):
        self.b = open(path, 'rb').read()
        assert self.b[:8] == b'T64MOEH1' and struct.unpack('>II', self.b[8:16]) == (NL, NE)
        al = lambda n: (n + 63) & ~63
        self.geom, o = [], 0
        for rows, cols in ((EF, D), (EF, D), (D, EF)):
            o = al(o); c = o; o += rows * cols // 2
            o = al(o); s = o; o += rows // 8 * ((cols + 63) // 64) * 2
            self.geom.append((rows, cols, c, s, o - s))
        self.rec = al(o); assert len(self.b) == 16 + NL * NE * self.rec
        self.cache = {}

    def mat(self, layer, e, i):
        key = (layer, e, i)
        if key not in self.cache:
            rows, cols, c, s, sn = self.geom[i]; p = 16 + (layer * NE + e) * self.rec
            self.cache[key] = decode_tiles(self.b[p + c:p + c + rows * cols // 2], self.b[p + s:p + s + sn], rows, cols)
        return self.cache[key]


def load_router(path):
    """g3_router.bin: BE f32 default_h[512], early_norm[512], W[layer][expert][512]."""
    a = _be(open(path, 'rb').read())
    assert a.size == 2 * D + NL * NE * D
    return a[:D], a[D:2 * D], a[2 * D:].reshape(NL, NE, D)


def route(router, source, initial):
    """Top-1 route for all layers from `source` (or default_h when initial). Strict max; any tie => error (C refuses).
    Returns ids[NL], gate[NL] (f32), logits[NL,NE]."""
    dflt, gam, W = router
    if initial:
        h = dflt
    else:
        s = F(0)
        for v in np.asarray(source, F): s = F(s + F(v * v))
        inv = F(F(1) / F(np.sqrt(F(F(s / F(D)) + F(1e-6)))))
        h = (np.asarray(source, F) * inv) * gam
    flat = W.reshape(NL * NE, D)
    acc = np.zeros(NL * NE, F)
    for i in range(D): acc = acc + flat[:, i] * h[i]      # sequential f32 over i, all (layer,expert) at once
    logits = acc.reshape(NL, NE)
    ids = np.zeros(NL, np.uint8); gate = np.zeros(NL, F)
    for l in range(NL):
        best = logits[l].max()
        if (logits[l] == best).sum() != 1: raise ValueError('router tie (C refuses)')
        ids[l] = int(np.argmax(logits[l]))
        d = F(0)
        for v in expf(logits[l] - best): d = F(d + v)
        gate[l] = F(F(1) / d)
    return ids, gate, logits


def lin(wm, vec, from_quant=None):
    """gemv + epilogue float: q6 * (scale/64). vec is quantized here unless from_quant=(act,scale)."""
    act, sc = from_quant if from_quant else quantize_act(vec)
    return q6_to_f(gemv_q6(*wm, act), sc)


def shared_ffn(blob, layer, x):
    """x = post-attention hidden. Returns (shared_out[512], act_n quant, n)."""
    act, sc = rmsnorm_quant(x, blob.ffn_norm(layer))
    g = lin(blob.mat(layer, WG), None, (act, sc)); u = lin(blob.mat(layer, WU), None, (act, sc))
    return lin(blob.mat(layer, WD), swiglu(g, u)), (act, sc)


def routed_ffn(blob, ex, layer, e, quant):
    act, sc = quant
    g = lin(ex.mat(layer, e, 0), None, (act, sc)); u = lin(ex.mat(layer, e, 1), None, (act, sc))
    return lin(ex.mat(layer, e, 2), swiglu(g, u))


def mix(x, shared, routed, gate):
    return (np.asarray(x, F) + (np.asarray(shared, F) + np.asarray(routed, F) * F(gate))).astype(F)

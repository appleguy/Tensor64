"""Independent attention + KV oracle for one decoder layer pass (t-train.17.3).
Pass = norm_quant -> WQ (+WK,WV on loop 0) -> rope -> int8 KV store (loop 0) -> attention over pos+1 keys -> WO -> residual."""
import numpy as np
import oracle as o
import fp32 as f
F = np.float32
NH, NKV, HD, CTX = 8, 2, 64, 256

class KV:
    """int8 K/V cache for one physical layer in the packed ABI layout: K planar ((pos>>3)*64+d)*8+(pos&7), V linear pos*64+d."""
    def __init__(self):
        self.kc = np.zeros((NKV, CTX * HD), np.int8); self.vc = np.zeros((NKV, CTX * HD), np.int8)
        self.ks = np.zeros((NKV, CTX), F); self.vs = np.zeros((NKV, CTX), F)

    def store(self, k, v, pos):
        for h in range(NKV):
            for src, bank, tab in ((k, self.kc, self.ks), (v, self.vc, self.vs)):
                x = np.asarray(src, F).reshape(NKV, HD)[h]
                m = max(F(np.max(np.abs(x))), F(1e-8)); sc = F(m / F(127)); tab[h, pos] = sc
                c = np.clip(o.rne(x * F(F(1) / sc)), -127, 127).astype(np.int8)
                if bank is self.kc: bank[h, ((pos >> 3) * HD + np.arange(HD)) * 8 + (pos & 7)] = c
                else: bank[h, pos * HD:(pos + 1) * HD] = c

    def keys(self, h, n):   # [n,64] through the planar layout
        a = self.kc[h].reshape(CTX // 8, HD, 8)
        return a[np.arange(n) >> 3, :, np.arange(n) & 7].astype(np.int32)

    def values(self, h, n): return self.vc[h].reshape(CTX, HD)[:n].astype(np.int32)

def rope(x, heads, pos, cos, sin):
    x = np.asarray(x, F).reshape(heads, 2, 32).copy()
    a, b = x[:, 0].copy(), x[:, 1].copy(); c, s = cos[pos], sin[pos]
    x[:, 0] = a * c - b * s; x[:, 1] = b * c + a * s
    return x.reshape(-1)

def attend(q, kv, pos):
    """Softmax attention with per-head q 13-bit quant (divide+RNE), int dot, float32 score chain, 15-bit weight quant."""
    n = pos + 1; q = np.asarray(q, F).reshape(NH, HD); out = np.empty((NH, HD), F)
    for h in range(NH):
        mx = max(F(np.max(np.abs(q[h]))), F(1e-8)); qs = F(mx / F(8191))
        qc = np.clip(o.rne(q[h] / qs), -8191, 8191).astype(np.int32)
        kd = kv.keys(h // 4, n) @ qc
        sc = ((kd.astype(F) * qs) * kv.ks[h // 4, :n]) * F(0.125)
        e = f.expf(sc - np.max(sc)); tot = f.seq_sum(e)
        w = (e / tot) * kv.vs[h // 4, :n]
        ws = max(F(np.max(w)) / F(32767), F(1e-12))
        wc = np.clip(o.rne(w / ws), 0, 32767).astype(np.int32)
        out[h] = (wc @ kv.values(h // 4, n)).astype(F) * ws
    return out.reshape(-1)

def attn_pass(W, kv, layer, x, pos, loop0):
    """Returns x after attention residual. W = fp32.Weights; kv = this physical layer's cache."""
    act, sc = f.norm_quant(x, W.attn_norm[layer]); m = W.w[layer]
    q = f.gemv_f32(*m[0], act, sc)
    if loop0:
        k = f.gemv_f32(*m[1], act, sc); v = f.gemv_f32(*m[2], act, sc)
    q = rope(q, NH, pos, W.rope_cos, W.rope_sin)
    if loop0:
        k = rope(k, NKV, pos, W.rope_cos, W.rope_sin); kv.store(k, v, pos)
    a = attend(q, kv, pos)
    a_act, a_sc = o.quantize_act(a)
    return x + f.gemv_f32(*m[3], a_act, a_sc)

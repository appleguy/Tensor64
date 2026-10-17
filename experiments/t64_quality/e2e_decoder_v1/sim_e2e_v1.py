#!/usr/bin/env python3
"""Host bit-exact simulator of the N64 e2e decoder v1 arithmetic.

Exactness contract (mirrored in benchmarks/n64/e2e_decoder_v1/e2e_core.c):
 * all GEMV dots are exact integers: INT4 code (-8..7) x INT16 activation (+-8191),
   per 8x64 tile floor(dot*Q15/512) in Q6, summed in int64 (must fit int32);
 * every other operation is a single IEEE-754 binary32 +,-,*,/ or sqrt, evaluated in the
   documented order (sequential sums), plus a deterministic exp built only from those ops;
 * lrintf == round-half-even (np.rint); no FMA contraction, no transcendental libm calls.
"""
from __future__ import annotations
import sys, zlib, json, hashlib
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.t64_quality.e2e_decoder_v1 import blobfmt as B  # noqa: E402
from experiments.t64_quality.e2e_decoder_v1.sim_source_fingerprint_v1 import sim_source_sha256  # noqa: E402

f32 = np.float32
EPS = f32(1e-6)
CTX = B.CTX
LOG2E = f32(1.44269504)
LN2 = f32(0.693147182)
EXP_C = [f32(1.0 / 5040.0), f32(1.0 / 720.0), f32(1.0 / 120.0), f32(1.0 / 24.0), f32(1.0 / 6.0), f32(0.5), f32(1.0), f32(1.0)]


def exp_f32(x: np.ndarray) -> np.ndarray:
    """Deterministic exp for float32 arrays; mirrors t64_expf() in e2e_core.c."""
    x = np.asarray(x, dtype=np.float32)
    lo = x < f32(-86.0)
    xc = np.minimum(np.maximum(x, f32(-86.0)), f32(87.0))
    y = xc * LOG2E
    n = np.rint(y).astype(np.int32)
    r = (y - n.astype(np.float32)) * LN2
    p = EXP_C[0]
    for c in EXP_C[1:]:
        p = p * r + c
    scale = ((n + 127).astype(np.int32) << 23).view(np.float32)
    res = p * scale
    return np.where(lo, f32(0.0), res).astype(np.float32)


def seq_sum(v: np.ndarray) -> np.float32:
    return np.cumsum(v.astype(np.float32), dtype=np.float32)[-1] if len(v) else f32(0.0)


def rms_norm(x, gamma):
    s = seq_sum(x * x)
    inv = f32(1.0) / np.sqrt(s / f32(512.0) + EPS)
    return ((x * inv) * gamma).astype(np.float32)


class Mat:
    def __init__(self, codes_blob: bytes, scales_blob: bytes, rows: int, cols: int):
        codes, sc = B.unpack_tiles(codes_blob, scales_blob, rows, cols)
        self.rows, self.cols, self.g = rows, cols, cols // 64
        self.codes = codes
        self.w = torch.from_numpy(np.ascontiguousarray(codes.reshape(rows, self.g, 64).transpose(1, 0, 2)).astype(np.float32))  # [G, rows, 64]
        self.sq = np.repeat(sc, 8, axis=0).astype(np.int64)  # [rows, G] per-row Q15
        self.scale_f = (self.sq.astype(np.float32) / f32(32768.0))  # [rows, G]

    def gemv_q6(self, act: np.ndarray) -> np.ndarray:
        a = torch.from_numpy(act.astype(np.float32).reshape(self.g, 64, 1))
        dots = torch.bmm(self.w, a)[:, :, 0].numpy().T  # exact: |partial sums| < 2**24
        dots = np.rint(dots).astype(np.int64)  # [rows, G]
        tile = (dots * self.sq) >> 9  # arithmetic shift == floor
        acc = tile.sum(axis=1)
        if acc.min() < -(1 << 31) or acc.max() > (1 << 31) - 1:
            raise OverflowError("Q6 accumulator exceeds signed 32 bits")
        return acc

    def linear(self, x: np.ndarray, with_scale=True):
        assert x.dtype == np.float32 and len(x) == self.cols
        if not np.isfinite(x).all():
            raise FloatingPointError("non-finite activation")
        amax = np.maximum(f32(1e-8), np.abs(x).max()).astype(np.float32)
        s = amax / f32(8191.0)
        inv = f32(1.0) / s
        a = np.clip(np.rint(x * inv), -8191, 8191).astype(np.int16)
        acc = self.gemv_q6(a)
        out = acc.astype(np.int32).astype(np.float32) * (s / f32(64.0))
        if not np.isfinite(out).all():
            raise FloatingPointError("non-finite output")
        return out.astype(np.float32)

    def row_dequant(self, r: int) -> np.ndarray:
        return (self.codes[r].astype(np.float32) * np.repeat(self.scale_f[r], 64)).astype(np.float32)


class Model:
    def __init__(self, blob_path: Path, tables_path: Path | None = None):
        blob = Path(blob_path).read_bytes()
        self.blob_sha256 = hashlib.sha256(blob).hexdigest()
        self.is_v2 = blob[:8] == B.MAGIC_V2
        t = B.parse_blob(blob)
        sec = lambda n: blob[t[n][0]:t[n][0] + t[n][1]]
        self.w = [{m: Mat(sec(f"L{l}.{m}.codes"), sec(f"L{l}.{m}.scales"), *B.MAT_SHAPE[m]) for m in B.MATS}
                  for l in range(B.LAYERS)]
        self.emb = Mat(sec("emb.codes"), sec("emb.scales"), B.VOCAB, B.D)
        fl = lambda n, shp: np.frombuffer(sec(n), dtype=">f4").astype(np.float32).reshape(shp)
        self.attn_norm = fl("attn_norm", (3, 512)); self.ffn_norm = fl("ffn_norm", (3, 512))
        self.final_norm = fl("final_norm", (512,)); self.step_embed = fl("step_embed", (B.STEPS, 512))
        self.rope_cos = fl("rope_cos", (CTX, 32)); self.rope_sin = fl("rope_sin", (CTX, 32))
        if self.is_v2:
            self.head_a = Mat(sec("head_a.codes"), sec("head_a.scales"), 128, 512)
            self.head_b = Mat(sec("head_b.codes"), sec("head_b.scales"), 8192, 128)
            self.engram_k_proj = Mat(sec("engram_k_proj.codes"), sec("engram_k_proj.scales"), 512, 512)
            self.engram_v_proj = Mat(sec("engram_v_proj.codes"), sec("engram_v_proj.scales"), 512, 512)
            self.engram_h_norm = fl("engram_h_norm", (512,))
            self.engram_k_norm = fl("engram_k_norm", (512,))
            tp = Path(tables_path) if tables_path else Path("/Volumes/NVM/Tensor64-Private/working/t64q1/engram_tables_l110.bin")
            t_data = tp.read_bytes()
            t_rows = [98317] * 4 + [163841] * 4
            self.engram_tables = []
            off = 256
            for r in t_rows:
                size = r * 66
                self.engram_tables.append(np.frombuffer(t_data[off:off + size], dtype=np.uint8).reshape(r, 66))
                off += size


def rope(x, heads, cos, sin):
    y = x.reshape(heads, 64).copy()
    a, b = y[:, :32].copy(), y[:, 32:].copy()
    y[:, :32] = a * cos - b * sin
    y[:, 32:] = b * cos + a * sin
    return y.reshape(-1).astype(np.float32)


def silu_mul(g, u):
    e = exp_f32(np.minimum(-g, f32(87.0)))
    return ((g / (f32(1.0) + e)) * u).astype(np.float32)


class Decoder:
    def __init__(self, model: Model):
        self.m = model
        self.reset()

    def reset(self):
        self.pos = 0
        self.tokens = []
        self.kc = np.zeros((3, 2, CTX, 64), np.int8); self.vc = np.zeros((3, 2, CTX, 64), np.int8)
        self.ks = np.zeros((3, 2, CTX), np.float32); self.vs = np.zeros((3, 2, CTX), np.float32)

    def _store_kv(self, l, k, v):
        p = self.pos
        for h in range(2):
            kh, vh = k[h * 64:(h + 1) * 64], v[h * 64:(h + 1) * 64]
            ks = np.maximum(f32(1e-8), np.abs(kh).max()) / f32(127.0)
            vs = np.maximum(f32(1e-8), np.abs(vh).max()) / f32(127.0)
            self.ks[l, h, p], self.vs[l, h, p] = ks, vs
            inv_ks = f32(1.0) / ks
            inv_vs = f32(1.0) / vs
            self.kc[l, h, p] = np.clip(np.rint(kh * inv_ks), -127, 127).astype(np.int8)
            self.vc[l, h, p] = np.clip(np.rint(vh * inv_vs), -127, 127).astype(np.int8)

    def _attention(self, l, q):
        n = self.pos + 1
        out = np.zeros(512, np.float32)
        for h in range(8):
            kvh = h // 4
            qh = q[h * 64:(h + 1) * 64]
            mx = np.maximum(f32(1e-8), np.abs(qh).max())
            qs = mx / f32(8191.0)
            qc = np.clip(np.rint(qh / qs), -8191, 8191).astype(np.int64)
            dots = (self.kc[l, kvh, :n].astype(np.int64) @ qc).astype(np.int32)
            sc = ((dots.astype(np.float32) * qs) * self.ks[l, kvh, :n]) * f32(0.125)
            mxs = sc.max()
            e = exp_f32(sc - mxs)
            ssum = seq_sum(e)
            wgt = (e / ssum) * self.vs[l, kvh, :n]
            mw = wgt.max()
            ws = mw / f32(32767.0)
            if ws < f32(1e-12): ws = f32(1e-12)
            wc = np.clip(np.rint(wgt / ws), 0, 32767).astype(np.int64)
            vd = (wc @ self.vc[l, kvh, :n].astype(np.int64)).astype(np.int32)
            out[h * 64:(h + 1) * 64] = vd.astype(np.float32) * ws
        return out

    def step(self, token: int, want_logits: bool):
        from experiments.t64_quality.export_engram_v2 import engram_v2_hash
        m = self.m
        self.tokens.append(token)
        x = m.emb.row_dequant(token)
        cos, sin = m.rope_cos[self.pos], m.rope_sin[self.pos]
        for r in range(B.LOOPS):
            for l in range(B.LAYERS):
                W = m.w[l]
                x = (x + m.step_embed[r * 3 + l]).astype(np.float32)
                n = rms_norm(x, m.attn_norm[l])
                q = rope(W["wq"].linear(n), 8, cos, sin)
                if r == 0:
                    k = rope(W["wk"].linear(n), 2, cos, sin)
                    v = W["wv"].linear(n)
                    self._store_kv(l, k, v)
                a = self._attention(l, q)
                x = (x + W["wo"].linear(a)).astype(np.float32)
                n = rms_norm(x, m.ffn_norm[l])
                g, u = W["wg"].linear(n), W["wu"].linear(n)
                x = (x + W["wd"].linear(silu_mul(g, u))).astype(np.float32)
                if m.is_v2 and r == 0 and l == 0:
                    toks2 = [self.tokens[-2] if len(self.tokens) >= 2 else B.VOCAB, self.tokens[-1]]
                    toks3 = [
                        self.tokens[-3] if len(self.tokens) >= 3 else B.VOCAB,
                        self.tokens[-2] if len(self.tokens) >= 2 else B.VOCAB,
                        self.tokens[-1]
                    ]
                    idx = [engram_v2_hash(2, k, toks2, 98317, seed=0) for k in range(4)] + \
                          [engram_v2_hash(3, k, toks3, 163841, seed=0) for k in range(4)]
                    rows = []
                    for ti, row_idx in enumerate(idx):
                        raw = m.engram_tables[ti][row_idx]
                        sc = np.frombuffer(raw[64:66].tobytes(), dtype=">f2").astype(np.float32)[0]
                        codes = raw[:64].view(np.int8).astype(np.float32)
                        rows.append(codes * sc)
                    mem = np.concatenate(rows, axis=0).astype(np.float32)
                    ek = m.engram_k_proj.linear(mem)
                    ev = m.engram_v_proj.linear(mem)
                    hn = rms_norm(x, m.engram_h_norm)
                    kn = rms_norm(ek, m.engram_k_norm)
                    dot = seq_sum(hn * kn)
                    scaled = dot / f32(np.sqrt(512.0))
                    gate = f32(1.0) / (f32(1.0) + exp_f32(np.array([-scaled], dtype=np.float32))[0])
                    x = (x + gate * ev).astype(np.float32)
        self.pos += 1
        if not want_logits:
            return None
        if m.is_v2:
            x_norm = rms_norm(x, m.final_norm)
            mid = m.head_a.linear(x_norm)
            return m.head_b.linear(mid)
        return m.emb.linear(rms_norm(x, m.final_norm))


def logits_crc(lg: np.ndarray) -> int:
    return zlib.crc32(lg.astype(">f4").tobytes()) & 0xffffffff


def generate(dec: Decoder, prompt, n_new, keep_logits=False):
    dec.reset()
    assert len(prompt) + n_new <= CTX
    lg = None
    for i, t in enumerate(prompt):
        lg = dec.step(int(t), i == len(prompt) - 1)
    toks, crcs, all_lg = [], [], []
    for j in range(n_new):
        t = int(np.argmax(lg))
        toks.append(t); crcs.append(logits_crc(lg))
        if keep_logits: all_lg.append(lg)
        if j + 1 < n_new:
            lg = dec.step(t, True)
    return toks, crcs, all_lg


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--blob", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--new", type=int, default=32)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    P = json.loads(a.prompts.read_text())
    d = Decoder(Model(a.blob))
    res = []
    for p in P["prompts"]:
        toks, crcs, _ = generate(d, p["ids"], a.new)
        res.append({"name": p["name"], "ids": p["ids"], "tokens": toks, "logit_crc32": [f"{c:08x}" for c in crcs]})
        print(p["name"], toks, flush=True)
    if a.out:
        a.out.write_text(json.dumps({"blob_sha256": d.m.blob_sha256,
                                     "sim_source_sha256": sim_source_sha256(),
                                     "results": res}, indent=1) + "\n")

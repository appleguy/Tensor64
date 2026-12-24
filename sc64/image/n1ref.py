#!/usr/bin/env python3
"""N1 host reference: greedy decoder in the console's integer arithmetic, reading only the packed image.

  n1ref.py IMAGEDIR --prompt "Once upon a time" [-n 64] [--trace T.json]   text and per-op checksums
  n1ref.py IMAGEDIR --score WINDOWS.npy [--count 8]                       teacher-forced NLL

Binary32 throughout; integer dots are exact. The manifest and resident segment select the shape, as for the C decoder:
core passes, experts per visit, expert gain, memory-row width (32 or 64) and format (binary16 or int8), QK-norm. Contract: n1-integer-path-20261221/RESULT.md section 2,
with RMSNorm eps 1e-5 (trainer). One token at a time with a KV cache, as the console runs.
Checksums are CRC32 of the big-endian bytes (f32, or int16 where the console holds int16)."""
import argparse, json, re, sys, time, zlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from trainer_core.l1 import quant
from readback_n1_image import unpack_dense, unpack_pair, tiles_to_mat

F = np.float32
HX, GAIN, EPS, WINDOW = 5, F(11.3185), F(1e-5), 128
BANKS = (1 << 22, 1 << 20, 1 << 20, 1 << 20, 1 << 18, 1 << 18, 1 << 18, 1 << 18)
SALTS = (0x47B55D71, 0xAE613E3B, 0x735A2D39, 0xE214C617, 0x236A71CD, 0xBBEF930D, 0x3107FAB9)
_t = (np.arange(-128, 128)+.5)/2.                  # gate table: -64 to 64, SiLU at the step middles, Q9
LUT = np.rint(512*_t/(1+np.exp(-_t))).astype('i8')
sat = {}


def f32(x): return np.asarray(x, F)
def rne(x, m): return np.clip(np.rint(x), -m, m).astype('i8')


class W4:
    def __init__(s, w, q, rows, cols):
        c, sc = tiles_to_mat(w, q, rows, cols); s.G = cols//64
        s.w = np.ascontiguousarray(c.astype(F).reshape(rows, s.G, 64).transpose(1, 0, 2))   # [G][rows][64]
        s.q = np.repeat(sc, 8, axis=1)                                                      # Q15 << exp, per row
    def gold(s, x):                           # sum over groups of floor(dot * scale / 512); |dot| <= 2^24 is exact in f32
        d = np.matmul(s.w, x.astype(F).reshape(s.G, 64, 1))[:, :, 0].astype('i8')
        return ((d*s.q) >> 9).sum(0)
    def __call__(s, x):
        a = max(F(np.abs(x).max()), F(1e-8)); sc = F(a/F(8191)); q6 = s.gold(rne(f32(x*F(F(1)/sc)), 8191))
        if np.abs(q6).max() > 2**31-1: sat['q6'] = sat.get('q6', 0)+1; q6 = np.clip(q6, -2**31, 2**31-1)
        return f32(f32(q6)*F(sc/F(64)))


def seq(x): return np.cumsum(x, dtype=F)[-1]
def rms(x): return f32(x*F(F(1)/np.sqrt(F(F(seq(f32(x*x))/F(len(x)))+EPS))))
def sigmoid(x): return f32(F(1)/f32(F(1)+quant.expf(-x)))
def silu(x): return f32(x*sigmoid(x))
def heads(f, x): return [np.stack(t) for t in zip(*map(f, x))]     # one scale per 64-wide head
def mf(a, b): return np.clip((a*b+16384) >> 15, -32768, 32767)


def pow2(x):                                  # largest k with amax * 2^k <= 8191, from the binary32 exponent
    r = F(F(8191)/max(F(np.abs(x).max()), F(1e-8))); k = int(np.frexp(r)[1])-1
    if not 0 <= k <= 30: raise ValueError(f'pow2 exponent {k}')
    return rne(f32(x*np.ldexp(F(1), k)), 8191), k


class Image:
    def __init__(s, d):
        d = Path(d); s.m = json.load(open(d/'manifest.json'))
        s.cart = np.memmap(d/'cart.bin', 'u1', 'r'); s.res = np.fromfile(d/'resident.bin', 'u1')
        s.width = s.m.get('engram_width', 32); s.site2 = s.m.get('site2', 0)     # second read: 1 same features, 2 its own values in each row
        s.across = s.width*(2 if s.site2 == 2 else 1); s.row_bytes = s.m.get('engram_row_bytes', 2*s.across)
        s.table = np.memmap(d/'engram_rows.bin', 'u1', 'r')
        s.banks = tuple(1 << b for b in s.m['engram_bits']) if 'engram_bits' in s.m else BANKS
        s.cache = {}
    def row(s, r):                                  # table row r; rows never cross a 512-byte sector (n1.h n1_row_at)
        per = 512//s.row_bytes; o = 512*(r//per)+s.row_bytes*(r % per); b = s.table[o:o+s.row_bytes].tobytes()
        if s.row_bytes == 2*s.across: return np.frombuffer(b, '>f2').astype(F)
        assert s.row_bytes == 2+s.across, 'unknown table row format'     # one binary16 scale, then int8 codes (image/rows8.py)
        return f32(np.frombuffer(b, 'i1', offset=2).astype(F)*np.frombuffer(b, '>f2', 1).astype(F)[0])
    def raw(s, pat):
        ns = sorted((n for n in s.m['cart'] if re.fullmatch(pat, n)), key=lambda n: int((re.findall(r'\d+$', n) or [0])[0]))
        return np.concatenate([s.cart[o:o+b] for o, b in (s.m['cart'][n] for n in ns)])
    def mats(s, pat, shapes, unpack=unpack_dense, raw=None):
        if pat not in s.cache:
            w, q = unpack((s.raw(pat) if raw is None else raw).reshape(-1, 1032)); i = 0; out = []
            for r, c in shapes:
                n = r//32*(c//64); out.append(W4(w[i:i+n], q[i:i+n], r, c)); i += n
            assert i == len(w), pat
            s.cache[pat] = out
        return s.cache[pat]
    def w8(s, pat):
        if pat not in s.cache:
            b = s.raw(pat).reshape(-1, 66048)
            s.cache[pat] = (np.frombuffer(b[:, :65536].tobytes(), 'i1').reshape(-1, 512).astype('f8'),   # exact integer dots
                            np.frombuffer(b[:, 65536:65792].tobytes(), '>f2').astype(F))
        return s.cache[pat]
    def seg(s, n):
        r = s.m['resident'][n]; b = s.res[r['off']:r['off']+r['bytes']]
        if r['fmt'] == 'gate-w8': return np.frombuffer(b.tobytes(), np.int8).reshape(r['shape'])
        return b if r['fmt'] == 'dense-w4' else np.frombuffer(b.tobytes(), '>f4').reshape(r['shape']).astype(F)
    def expert(s, L, e): return s.mats(f'{L}\\.expert{e}', ((64, 512), (32, 512), (512, 64)), unpack_pair)
    def residual(s, L, e): return s.expert(L, f'{e}r') if f'{L}.expert{e}r' in s.m['cart'] else None   # a second set for this expert (pack_n1.py)


class N1:
    def __init__(s, d):
        s.i = i = Image(d); s.g = {n: i.seg(n) for n in ('attention_gain', 'ffn_gain', 'reread_gain', 'final_gain', 'route_offset', 'engram.filter')}
        s.passes, s.topk = i.m.get('passes', 3), i.m.get('topk', 32)
        s.per, s.shw = 2*i.m.get('wide', 0) or 1, i.m.get('shared_ffn', 128)
        s.sites, s.gain = 5*s.passes, F(i.m.get('expert_gain', GAIN))
        s.qk = {k: i.seg(f'attention.{k}_norm') for k in ('q', 'k') if f'attention.{k}_norm' in i.m['resident']}
        s.gate = [i.seg(f'attention.gate_{k}') for k in ('w8', 'sc', 'bias')] if 'attention.gate_w8' in i.m['resident'] else None
        s.cos, s.sin = quant.rope_tables(WINDOW)
        s.head = i.w8(r'head\.\d+')
        s.dump = None; s.reset()
    def reset(s): s.kv = {}; s.ids = []; s.raws = []; s.fars = []; s.tr = None; s.routes = []
    def t(s, name, x, dt='>f4'):
        if s.tr is not None: s.tr.append([name, f'{zlib.crc32(np.asarray(x).astype(dt).tobytes()):08x}', int(np.size(x)), dt])
        return x
    def glu(s, m, x): return m[2](f32(silu(m[0](x))*m[1](x)))
    def rope(s, x, p):
        c, n = s.cos[p], s.sin[p]; a, b = x[:, :32], x[:, 32:]
        return np.concatenate([f32(f32(a*c)-f32(b*n)), f32(f32(b*c)+f32(a*n))], 1)
    def qk_norm(s, x, kind, at):                    # [heads][64]; at: stem0 stem1 core A-E coda (n1.h n1_qk)
        if kind not in s.qk: return x
        return np.stack([f32(f32(h*F(F(1)/np.sqrt(F(F(seq(f32(h*h))*F(1/64))+F(1e-6)))))*s.qk[kind][at]) for h in x])
    def head_gate(s, x, at):                        # n1.h n1_head_gate: x at 2^8 in int16, int8 rows, one sigmoid a query head
        w, sc, bias = s.gate; v = f32(x*F(256)); a = f32(np.abs(v)+F(0.5))
        q = np.where(a < 32768, np.minimum(a, F(32767)).astype(np.int64), 32767)*np.where(v < 0, -1, 1)
        rows = np.empty((8, 512), np.int64); rows[[0, 4, 1, 5, 2, 6, 3, 7]] = w[at].reshape(512, 8).T
        return sigmoid(f32(f32((rows @ q).astype(F)*sc[at])+bias[at]))
    def attn(s, site, q, k, v, o, x, at, append=True):
        p = len(s.ids)-1; tag = f'site{site}'
        if append:
            K, V = s.rope(s.qk_norm(k(x).reshape(4, 64), 'k', at), p), v(x).reshape(4, 64)
            s.kv.setdefault(site, []).append([*heads(quant.quantize_kv, K), *heads(quant.quantize_kv, V)])
        Q, qs = heads(quant.quantize_q, s.rope(s.qk_norm(q(x).reshape(8, 64), 'q', at), p))
        kc, ks, vc, vs = (np.stack([e[j] for e in s.kv[site]]) for j in range(4))
        r = quant.attention_fixed(Q[None], qs[None], kc, ks, vc, vs, causal=np.ones((1, len(kc)), bool), heads=8, gate=None if s.gate is None else s.head_gate(x, at)).reshape(-1)
        return s.t(tag+'.attn' + ('' if append else '.reread'), o(s.t(tag+'.av' + ('' if append else '.reread'), r)))
    def dense(s, n, gi, site, x):
        P = {k: s.i.mats(rf'{n}\.{k}\.\d+', [sh])[0] for k, sh in dict(Q=(512, 512), K=(256, 512), V=(256, 512), O=(512, 512), G=(1152, 512), U=(1152, 512), D=(512, 1152)).items()}
        x = f32(x+s.attn(site, P['Q'], P['K'], P['V'], P['O'], f32(rms(x)*s.g['attention_gain'][gi]), {'stem0': 0, 'stem1': 1, 'coda': 7}[n]))
        return s.t(n+'.out', f32(x+s.glu((P['G'], P['U'], P['D']), f32(rms(x)*s.g['ffn_gain'][gi]))))
    def engram(s, x):
        ids, pos = s.ids, len(s.ids)-1; W = s.i.width; raw = np.zeros((8, s.i.across), F); off = 0; keys = []
        for b, n in enumerate(s.i.banks):
            order = 2 if b == 0 else 3 if b < 4 else 4
            if pos >= order-1:
                if b == 0: r = ids[-2]*2048+ids[-1]
                else:
                    h = SALTS[b-1]
                    for t in ids[-order:]: h = ((h ^ t)*16777619) & 0xffffffff
                    r = h & (n-1)
                raw[b] = s.i.row(off+r); keys.append(off+r)
            off += n
        present = np.repeat([pos >= o-1 for o in (2, 3, 3, 3, 4, 4, 4, 4)], W)
        def mix(rows):
            feat = rows[-1].copy()
            for d in range(min(4, pos+1)): feat = f32(feat+f32(rows[-1-d]*s.g['engram.filter'][d]))
            return f32(feat*present)
        s.raws.append(raw[:, :W].reshape(-1)); feat = s.t('engram.feat', mix(s.raws))
        if s.i.site2 == 2:
            s.fars.append(raw[:, W:].reshape(-1)); s.feat2 = mix(s.fars)
        else:
            s.feat2 = feat
        return s.recall(x, feat, 'ngram', 'engram.out')
    def recall(s, x, feat, name, tag):
        K, V = s.i.mats(rf'{name}\.kv\.\d+', [(512, len(feat)), (512, len(feat))])
        g = sigmoid(f32([F(seq(f32(rms(x)*rms(K(feat)))))/F(np.sqrt(F(512)))]))
        return s.t(tag, f32(x+f32(g*V(feat))))
    def route(s, L, site, zr):
        c, rs = s.i.w8(rf'{L}\.route\.\d+'); v = f32(zr*F(256))          # contract 12-21 4:35 AM: fixed scale 2^8, half away from zero
        q = np.clip(np.sign(v)*np.floor(f32(np.abs(v)+F(.5))), -32767, 32767); s.t(f'route{site}.q', q, '>i2')
        sat['router_peak'] = max(sat.get('router_peak', 0), int(np.abs(q).max())); logit = f32(f32(f32(c@q)*rs)*F(1/256))[:s.g['route_offset'].shape[-1]]
        sc = sigmoid(s.t(f'route{site}.logit', logit)); ids = np.argsort(-f32(sc+s.g['route_offset'][site]), kind='stable')[:s.topk//s.per]
        tot = max(seq(sc[ids]), F(1e-9)); mix = f32(sc[ids]/tot); w = F(sc[ids].max()/tot); k = 0
        if s.per > 1: ids = (s.per*ids[:, None]+np.arange(s.per)).ravel(); mix = np.repeat(mix, s.per)   # pieces of a pick, same weight
        s.t(f'route{site}.ids', ids, '>i2'); s.routes.append(ids)               # shared headroom, as n1.h n1_choose: the largest weight still fits
        while k < 8 and F(w*F(32768 << (k+1))) <= F(32767): k += 1
        s.mixk = k
        return ids, s.t(f'route{site}.mix', np.clip(np.rint(f32(mix*F(32768 << k))), 0, 32767).astype('i8'), '>i2')
    def experts(s, L, site, u1, u2, ids, mq):
        x1, k1 = pow2(u1); x2, k2 = pow2(u2); s.t(f'pair{site}.x1', x1, '>i2'); s.t(f'pair{site}.x2', x2, '>i2')
        U = s.i.mats(f'up_shared{L}', [(32*s.per, 512)], raw=s.i.seg(f'core.{ord(L)-65}.up_shared'))[0].gold(x2)
        gs, us = k1+5, k2+3-HX
        if us < 0: raise ValueError(f'content shift {us}')
        acc = np.zeros(512, 'i8')
        for e, m in zip(ids, mq):
            g, u, d = s.i.expert(L, e); r = s.i.residual(L, e); gate, own = g.gold(x1), u.gold(x2)
            if r: gate, own = gate+r[0].gold(x1), own+r[1].gold(x2)
            act = LUT[128+np.clip(gate >> gs, -128, 127)]
            c = np.concatenate([own, U[32*(e % s.per):32*(e % s.per)+32]]) >> us; n = int((np.abs(c) > 32767).sum())
            if n: sat['content'] = sat.get('content', 0)+n
            h = mf(mf(act, np.clip(c, -32767, 32767)), m); acc += d.gold(h)
            if r: acc += r[2].gold(h)
        if np.abs(acc).max() >= 2**47: raise ValueError('48-bit expert sum')
        return s.t(f'pair{site}.out', f32(f32(f32(acc)*np.ldexp(F(1), -(HX+3+s.mixk)))*s.gain))
    def core(s, L, v, x):
        i, site = s.i, 5*v+ord(L)-65
        if s.dump is not None: s.dump[f'x.{site}.{len(s.ids)-1}'] = x
        q, k, vv = i.mats(rf'{L}\.qkv\.\d+', [(512, 512), (256, 512), (256, 512)]); o, = i.mats(rf'{L}\.o\.\d+', [(512, 512)])
        zr = f32(rms(x)*s.g['attention_gain'][site+2])
        ids, mq = s.route(L, site, zr); at = 2+ord(L)-65; r = s.attn(site+2, q, k, vv, o, zr, at)
        if L == 'E':
            x = f32(x+r); r = s.attn(site+2, q, k, vv, o, f32(rms(x)*s.g['reread_gain'][v]), at, append=False)
        x = f32(x+r); z = f32(rms(x)*s.g['ffn_gain'][site+2]); W = i.mats('refine', s.wide)
        u1 = rms(f32(z+s.glu(W, z))); u2 = rms(f32(u1+s.glu(W, u1)))
        ch = s.experts(L, site, u1, u2, ids, mq); ch = f32(ch+s.glu(i.mats(rf'{L}\.shared', ((s.shw, 512), (s.shw, 512), (512, s.shw))), z))
        if v:
            a, b = i.mats(rf'{L}{v+1}\.adapter', s.adapt); ch = f32(ch+b(a(z)))
        return s.t(f'core{site}.out', f32(x+ch))
    wide = ((128, 512), (128, 512), (512, 128)); adapt = ((64, 512), (512, 64))
    def step(s, tok, trace=False):
        if len(s.ids) >= WINDOW: raise ValueError('window full')
        s.tr = [] if trace else None; s.routes = []; s.ids.append(int(tok)); c, rs = s.head
        x = s.t('embed', f32(c[tok].astype(F)*rs[tok]))
        x = s.dense('stem1', 1, 1, s.engram(s.dense('stem0', 0, 0, x)))
        for v in range(s.passes):
            if v == 1 and s.i.site2: x = s.recall(x, s.feat2, 'ngram2', 'second.out')
            for L in 'ABCDE': x = s.core(L, v, x)
        x = f32(rms(s.dense('coda', s.sites+2, s.sites+2, x))*s.g['final_gain'])
        a = F(max(F(np.abs(x).max()), F(1e-8))/F(8191)); q = rne(f32(x*F(F(1)/a)), 8191); s.t('head.q', q, '>i2')
        y = s.t('logits', f32(f32(f32(c@q)*rs)*a))
        if not np.isfinite(y).all(): raise ValueError('nonfinite logits')
        return y


class Tok:
    """Byte-level BPE, enough of the GPT-2 scheme for this 2,048-entry vocabulary."""
    def __init__(s, p):
        t = json.load(open(p)); s.v = t['model']['vocab']; s.d = {i: k for k, i in s.v.items()}
        s.r = {tuple(m.split(' ') if isinstance(m, str) else m): i for i, m in enumerate(t['model']['merges'])}
        keep = [*range(33, 127), *range(161, 173), *range(174, 256)]; ex = [b for b in range(256) if b not in keep]
        s.b = {b: chr(b) for b in keep} | {b: chr(256+i) for i, b in enumerate(ex)}; s.u = {c: b for b, c in s.b.items()}
    def encode(s, text):
        out = []
        for w in re.findall(r"'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+", text):
            p = [s.b[b] for b in w.encode()]
            while len(p) > 1:
                k = min(range(len(p)-1), key=lambda i: s.r.get((p[i], p[i+1]), 1 << 30))
                if (p[k], p[k+1]) not in s.r: break
                p[k:k+2] = [p[k]+p[k+1]]
            out += [s.v[x] for x in p]
        return out
    def decode(s, ids): return b''.join(b'<eos>' if i == 0 else bytes(s.u[c] for c in s.d[int(i)]) for i in ids).decode('utf8', 'replace')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('image'); ap.add_argument('--prompt', action='append'); ap.add_argument('-n', type=int, default=64)
    ap.add_argument('--trace', type=Path); ap.add_argument('--dump', type=Path, help='npz of every core layer input, first prompt'); ap.add_argument('--score'); ap.add_argument('--count', type=int, default=4); ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--tokenizer', default='/Volumes/sNVM/workspaces/Tensor64/research/custom-model-from-scratch-20261209/pebble-2k-tokenizer.json')
    a = ap.parse_args(); m = N1(a.image); tk = Tok(a.tokenizer)
    if a.score:
        d = np.load(a.score, mmap_mode='r'); tot = n = 0
        for w in range(a.start, a.start+a.count):
            m.reset(); t0 = time.time(); l = k = 0
            if d[w, 2].any() or (np.diff(d[w, 3]) != 1).any(): print('window', w, 'skipped: more than one document'); continue
            for x, y, live in zip(d[w, 0], d[w, 1], d[w, 4]):
                g = m.step(x).astype('f8'); l += live*(np.logaddexp.reduce(g)-g[y]); k += live
            print(f'window {w} nll/token {l/k:.6f} ({time.time()-t0:.1f}s)', flush=True); tot += l; n += k
        print(f'mean {tot/max(n, 1):.6f} over {n} tokens, saturations {sat}')
    traces = []
    for p in a.prompt or []:
        m.reset(); m.dump = {} if a.dump and not traces else None; ids = tk.encode(p); assert tk.decode(ids) == p, 'tokenizer round trip'; t0 = time.time(); rec = []; crcs = []
        n0 = len(ids); i = 0
        while i < len(ids) and i < WINDOW:
            y = m.step(ids[i], trace=bool(a.trace) and i < n0); i += 1
            crcs.append(f"{zlib.crc32(y.astype('>f4').tobytes()):08x}")
            if m.tr: rec.append(dict(pos=i-1, token=ids[i-1], ops=m.tr))
            if i == len(ids) and len(ids) < n0+a.n:
                nxt = int(np.argmax(y))
                if nxt == 0: break
                ids.append(nxt)
        print(f'--- {time.time()-t0:.1f}s, {n0} prompt + {len(ids)-n0} new, saturations {sat}\n{tk.decode(ids)}', flush=True)
        if m.dump: np.savez(a.dump, ids=ids[:n0], **{k: v for k, v in m.dump.items() if int(k.split('.')[2]) < n0})
        traces.append(dict(prompt=p, prompt_tokens=n0, ids=ids, logit_crc=crcs, traces=rec))
    if a.trace: a.trace.write_text(json.dumps(traces))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Readback: decode every mapped block of n1_image.bin with independent unpackers
(sc64/ladder/pairk/check.py:26-30 for dense, inverse of newcheck.pack for experts) and compare to
weights.npz; verify block offsets vs cart/boot/loads and payload.h SRC0/SRC1."""
import json, re, sys
import numpy as np
import build_n1_image as B

def unpack_dense(t):                      # t: (T,1032) -> w (T,32,64), s (T,4)
    u = t[:, :1024].reshape(-1, 4, 32, 8)
    w = np.stack((u & 15, u >> 4), axis=-1).transpose(0, 1, 3, 2, 4).reshape(-1, 32, 64).astype('i8')-8
    return w, np.ascontiguousarray(t[:, 1024:]).view('>u2').astype('i8').reshape(-1, 4)

def unpack_pair(t):
    u = t[:, :1024].reshape(-1, 2, 64, 8).transpose(0, 1, 3, 2)      # [half][r8][col]
    z = np.concatenate([u & 15, u >> 4], axis=2).reshape(-1, 32, 64).astype('i8')-8
    return z, np.ascontiguousarray(t[:, 1024:]).view('>u2').astype('i8').reshape(-1, 4)

def tiles_to_mat(w, s, rows, cols):       # rb-major, g-minor tiles -> codes (rows,cols), scales (G, rows//8)
    RB, G = rows//32, cols//64
    c = w.reshape(RB, G, 32, 64).transpose(0, 2, 1, 3).reshape(rows, cols)
    sc = s.reshape(RB, G, 4).transpose(1, 0, 2).reshape(G, rows//8)
    return c, sc

def main():
    img = np.fromfile(B.OUT/'n1_image.bin', 'u1')
    assert img.size == B.SIZE, img.size
    cov = json.load(open(B.OUT/'coverage.json'))
    src = B.Src(); z = src.z; bad = 0; n = 0
    for name, (off, size, T) in cov['mapped'].items():
        t = img[off:off+size].reshape(T, B.TILE)
        m = re.fullmatch(r'([A-E])\.expert(\d+)', name)
        if m:
            L, k = ord(m[1])-65, int(m[2]); ok = True; i = 0
            for p, (r, c) in zip(('gate', 'up', 'down'), ((64, 512), (32, 512), (512, 64))):
                cnt = (r//32)*(c//64)
                w, s = unpack_pair(t[i:i+cnt]); i += cnt
                cc, ss = tiles_to_mat(w, s, r, c)
                ok &= (cc == z[f'core.{L}.{p}.codes'][k]).all() and (ss == (z[f'core.{L}.{p}.scales'][k].astype('i8') << int(z[f'core.{L}.{p}.exp'][k]))).all()
        else:
            # compare against B.sel() source split: recompute reference matrices list
            ok = True
            w, s = unpack_dense(t)
            ref = B.sel(src, name)
            ok = bool((ref == t).all())     # tile bytes identical (packer self-consistency)
            # semantic check: decoded codes equal the npz slice
            mats = mats_for(name, z)
            i = 0
            for (cdz, scz, e) in mats:
                r, c = cdz.shape; cnt = (r//32)*(c//64)
                cc, ss = tiles_to_mat(w[i:i+cnt], s[i:i+cnt], r, c); i += cnt
                ok &= (cc == cdz).all() and (ss == (scz.astype('i8') << e)).all()
            ok &= (i == T)
        n += 1; bad += (not ok)
        if not ok: print('MISMATCH', name)
    # marker blocks must differ from any packed data and be deterministic
    for name, (off, size, T) in cov['marker'].items():
        assert bytes(img[off:off+size]) == B.marker(name, size), name
    # offsets: cart vs boot/loads rom
    m = json.load(open(B.MAP)); off_bad = 0
    for r in m['boot']+[x for x in m['loads'] if 'rom' in x]:
        if r['block'] in m['cart'] and m['cart'][r['block']] != r['rom']:
            off_bad += 1
    # payload.h SRC0/SRC1
    h = (B.R/'readiness-20261219/interface/m19/payload.h').read_text()
    def arr(nm): return [int(x) for x in re.search(nm+r'\[\d+\]\s*=\s*\{([^}]*)\}', h)[1].replace('\n', ' ').split(',') if x.strip()]
    s0, s1 = arr('T64_M19_SRC0'), arr('T64_M19_SRC1')
    sb = 0; chk = 0
    for c in m['consumers']:
        ins = c['inputs']; i = c['i']
        for want, tab in zip([x['payload'] for x in ins][:2], (s0, s1)):
            chk += 1; sb += (tab[i] != want)
    print(f'blocks checked {n} bad {bad}; rom-vs-cart offset mismatches {off_bad}; SRC checks {chk} mismatches {sb}')
    return bad or off_bad or sb

def mats_for(name, z):
    def M(b): return (z[b+'.codes'], z[b+'.scales'], int(z[b+'.exp']))
    sl = None
    m = re.fullmatch(r'([A-E])\.(qkv|o)\.(\d+)', name)
    if m:
        L = ord(m[1])-65; ps = ['q', 'k', 'v'] if m[2] == 'qkv' else ['o']
        return slice_mats([M(f'core.{L}.attention.{p}.weight') for p in ps], int(m[3])*64, 64)
    m = re.fullmatch(r'([A-E])\.shared', name)
    if m: return [M(f'core.{ord(m[1])-65}.shared.{p}.weight') for p in ('gate', 'up', 'down')]
    if name == 'refine': return [M(f'wide.{p}.weight') for p in ('gate', 'up', 'down')]
    m = re.fullmatch(r'([A-E])([23])\.adapter', name)
    if m: return [M(f'core.{ord(m[1])-65}.adapters.{int(m[2])-2}.{q}.weight') for q in (0, 1)]
    m = re.fullmatch(r'(stem[01]|coda)\.([QKVOGUD])\.(\d+)', name)
    if m:
        d = {'stem0': 0, 'stem1': 1, 'coda': 2}[m[1]]; per = 36 if m[2] == 'D' else 32
        return slice_mats([M(f'dense.{d}.{B.DENSE[m[2]]}.weight')], int(m[3])*per, per)
    m = re.fullmatch(r'head\.(\d+)', name)
    if m: return slice_mats([M('embedding.weight')], int(m[1])*64, 64)
    m = re.fullmatch(r'ngram\.kv\.(\d+)', name)
    if m: return slice_mats([M('engram.key.weight'), M('engram.value.weight')], int(m[1])*64, 64)

def slice_mats(mats, start, cnt):
    """Take tiles [start,start+cnt) of the concatenated tile stream as sub-matrices (row-block aligned)."""
    out = []; pos = 0
    for c, s, e in mats:
        r, cols = c.shape; G = cols//64; T = (r//32)*G
        lo, hi = max(start, pos), min(start+cnt, pos+T)
        if lo < hi:
            assert (lo-pos) % G == 0 and (hi-pos) % G == 0
            r0, r1 = (lo-pos)//G*32, (hi-pos)//G*32
            out.append((c[r0:r1], s[:, r0//8:r1//8], e))
        pos += T
    return out

if __name__ == '__main__':
    sys.exit(1 if main() else 0)

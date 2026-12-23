#!/usr/bin/env python3
"""Build the packed N1 cartridge image from map.json (cart) + role-1 weights.npz.
Image index == absolute cart ROM offset (the 2 MiB program area [0,0x200000) is zero).
Run: python3 -B build_n1_image.py [--no-bin]   (see RESULT.md, TILE-TABLE.md)"""
import hashlib, json, os, re, sys
from pathlib import Path
import numpy as np

R = Path(os.environ.get('N1_ROOT', '/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/integrated-20261214'))
MAP = R/'readiness-20261219/interface/m19/map.json'
NPZ = R/'n1-intswarm-20261217/role-1/weights.npz'
OUT = Path(__file__).resolve().parent
TILE = 1032
SIZE = 63026440
DENSE = {'Q': 'attention.q', 'K': 'attention.k', 'V': 'attention.v', 'O': 'attention.o',
         'G': 'ffn.gate', 'U': 'ffn.up', 'D': 'ffn.down'}


def fold(scales, exp):
    """npz scales [groups, rows//8] u16 Q15; fold the shared exponent (all 0 here)."""
    s = scales.astype(np.int64) << int(exp)
    if s.max() > 65535:
        raise ValueError('scale<<exp exceeds u16')
    return s


def dense_tiles(codes, scales, exp):
    """rsp_l1w4r layout (checks/down.py:97-106): tile (rb,g) = 1024 B [rowgrp4][pair32][row8],
    lo nibble = even column; then 4 x u16BE scales. Order rb-major, group-minor."""
    rows, cols = codes.shape
    RB, G = rows//32, cols//64
    z = (codes.astype(np.int16)+8).reshape(RB, 4, 8, G, 32, 2).transpose(0, 3, 1, 4, 2, 5)
    w = (z[..., 0]+16*z[..., 1]).astype('u1').reshape(RB, G, 1024)
    s = fold(scales, exp).reshape(G, RB, 4).transpose(1, 0, 2).astype('>u2', order='C').view('u1').reshape(RB, G, 8)
    return np.concatenate([w, s], axis=-1).reshape(RB*G, TILE)


def pair_tiles(codes, scales, exp):
    """expert pair-kernel layout (sc64/ladder/pairk/newcheck.py:2-5): tile = [half2][col64][row8],
    lo nibble = row r, hi nibble = row r+8 of each 16-row half; then 4 x u16BE scales."""
    rows, cols = codes.shape
    RB, G = rows//32, cols//64
    z = (codes.astype(np.int16)+8).reshape(RB, 32, G, 64).transpose(0, 2, 1, 3).astype('u1').reshape(-1, 2, 16, 64)
    w = (z[:, :, :8]|(z[:, :, 8:] << 4)).transpose(0, 1, 3, 2).reshape(RB*G, 1024)
    s = fold(scales, exp).reshape(G, RB, 4).transpose(1, 0, 2).astype('>u2', order='C').view('u1').reshape(RB*G, 8)
    return np.concatenate([w, s], axis=-1)


class Src:
    def __init__(self):
        self.z = np.load(NPZ)
        self.cache = {}

    def mat(self, base):
        return self.z[base+'.codes'], self.z[base+'.scales'], int(self.z[base+'.exp'])

    def dense(self, base):
        if base not in self.cache:
            self.cache[base] = dense_tiles(*self.mat(base))
        return self.cache[base]


def sel(src, name):
    """-> (kind, spec) ; spec = list of (npz base, expected tiles); None if UNKNOWN."""
    m = re.fullmatch(r'([A-E])\.expert(\d+)', name)
    if m:
        L, k = ord(m[1])-65, int(m[2])
        z = src.z
        t = [pair_tiles(z[f'core.{L}.{p}.codes'][k], z[f'core.{L}.{p}.scales'][k], z[f'core.{L}.{p}.exp'][k]) for p in ('gate', 'up', 'down')]
        return np.concatenate(t)
    m = re.fullmatch(r'([A-E])\.(qkv|o)\.(\d+)', name)
    if m:
        L, n = ord(m[1])-65, int(m[3])
        parts = ['q', 'k', 'v'] if m[2] == 'qkv' else ['o']
        t = np.concatenate([src.dense(f'core.{L}.attention.{p}.weight') for p in parts])
        return t[64*n:64*n+64]
    m = re.fullmatch(r'([A-E])\.shared', name)
    if m:
        L = ord(m[1])-65
        return np.concatenate([src.dense(f'core.{L}.shared.{p}.weight') for p in ('gate', 'up', 'down')])
    if name == 'refine':
        return np.concatenate([src.dense(f'wide.{p}.weight') for p in ('gate', 'up', 'down')])
    m = re.fullmatch(r'([A-E])([234])\.adapter', name)
    if m:
        L, P = ord(m[1])-65, int(m[2])-2
        return np.concatenate([src.dense(f'core.{L}.adapters.{P}.{q}.weight') for q in (0, 1)])
    m = re.fullmatch(r'(stem[01]|coda)\.([QKVOGUD])\.(\d+)', name)
    if m:
        d = {'stem0': 0, 'stem1': 1, 'coda': 2}[m[1]]
        per = 36 if m[2] == 'D' else 32
        base = f"dense.{d}.{DENSE[m[2]].replace('.', '.', 1)}.weight"
        t = src.dense(base)
        n = int(m[3])
        return t[per*n:per*n+per]
    m = re.fullmatch(r'head\.(\d+)', name)
    if m:
        n = int(m[1])
        return src.dense('embedding.weight')[64*n:64*n+64]
    m = re.fullmatch(r'ngram(2?)\.kv\.(\d+)', name)
    if m:
        key, value = ('site2_key', 'site2_value') if m[1] else ('engram.key', 'engram.value')     # 2: the second read's
        t = np.concatenate([src.dense(key+'.weight'), src.dense(value+'.weight')])
        n = int(m[2])
        return t[64*n:64*n+64]
    return None   # includes *.route.N (W8 router layout UNKNOWN) and anything unrecognised


def marker(name, n):
    seed = hashlib.sha256(('N1-UNMAPPED:'+name).encode()).digest()
    return (seed*(n//32+1))[:n]


def main():
    m = json.load(open(MAP))
    cart = m['cart']
    raw = {}
    for k in ('boot', 'loads'):
        for r in m[k]:
            raw[r['block']] = r['raw']
    src = Src()
    img = bytearray(SIZE)
    mapped, marked, spans = {}, {}, []
    for name, off in cart.items():
        t = sel(src, name)
        if t is not None:
            blob = t.tobytes()
            if name in raw and raw[name] != len(blob):
                raise SystemExit(f'size mismatch {name} {len(blob)} vs {raw[name]}')
            mapped[name] = [off, len(blob), t.shape[0]]
        else:
            n = raw.get(name) or (41280 if re.search(r'\.expert\d+$', name) else None)
            if n is None:
                raise SystemExit(f'no size for {name}')
            blob = marker(name, n)
            marked[name] = [off, n, n//TILE]
        if off+len(blob) > SIZE:
            raise SystemExit('block beyond image '+name)
        img[off:off+len(blob)] = blob
        spans.append((off, off+len(blob), name))
    spans.sort()
    for a, b in zip(spans, spans[1:]):
        if a[1] > b[0]:
            raise SystemExit(f'overlap {a[2]} {b[2]}')
    cov = dict(image_bytes=SIZE, ordering='image index = absolute cart ROM offset; [0,0x200000) program area zero',
               mapped_blocks=len(mapped), mapped_bytes=sum(v[1] for v in mapped.values()),
               marker_blocks=len(marked), marker_bytes=sum(v[1] for v in marked.values()),
               marker_classes=sorted({re.sub(r'\d+', 'N', k) for k in marked}),
               mapped=mapped, marker=marked)
    (OUT/'coverage.json').write_text(json.dumps(cov, sort_keys=True))
    sha = hashlib.sha256(img).hexdigest()
    print('mapped', len(mapped), cov['mapped_bytes'], 'marker', len(marked), cov['marker_bytes'], 'sha256', sha)
    if '--no-bin' not in sys.argv:
        (OUT/'n1_image.bin').write_bytes(img)
        (OUT/'n1_image.sha256').write_text(sha+'  n1_image.bin\n')


if __name__ == '__main__':
    main()

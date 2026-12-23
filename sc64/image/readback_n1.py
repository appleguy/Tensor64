#!/usr/bin/env python3
"""Decode every packed block with unpackers that do not call the packer, and require that the blocks
of each tensor cover it exactly once. Usage: readback_n1.py OUTDIR  (exit 0 = exact)"""
import hashlib, json, re, sys
from pathlib import Path
import numpy as np
from readback_n1_image import unpack_dense, unpack_pair, tiles_to_mat

O = Path(sys.argv[1]); M = json.load(open(O/'manifest.json')); z = np.load(M['export']); emb = np.load(O/'embedding_w8.npz')
img = np.memmap(O/'cart.bin', 'u1', 'r'); res = np.fromfile(O/'resident.bin', 'u1')
bad, used = [], set()
D = {'Q': 'attention.q', 'K': 'attention.k', 'V': 'attention.v', 'O': 'attention.o', 'G': 'ffn.gate', 'U': 'ffn.up', 'D': 'ffn.down'}
def get(n):
    o, b = M['cart'][n]; used.add(n); return np.asarray(img[o:o+b])
def join(pat):
    ns = sorted((n for n in M['cart'] if re.fullmatch(pat, n)), key=lambda n: int(re.findall(r'\d+', n)[-1]))
    return np.concatenate([get(n) for n in ns])
def same(tag, ok):
    if not ok: bad.append(tag)
def w4(tag, raw, names, unpack=unpack_dense, plane=None):
    w, s = unpack(raw.reshape(-1, 1032)); i = 0
    for n in names:
        c, q, e = z[n+'.codes'], z[n+'.scales'], z[n+'.exp']
        if plane is not None: c, q, e = c[plane], q[plane], e[plane]
        r, k = c.shape; t = r//32*(k//64); cc, ss = tiles_to_mat(w[i:i+t], s[i:i+t], r, k); i += t
        same(f'{tag}:{n}', np.array_equal(cc, c) and np.array_equal(ss, q.astype('i8') << int(e)))
    same(tag+':length', i == len(w))
def w8(tag, raw, codes, bits):
    b = raw.reshape(-1, 66048); c = np.frombuffer(b[:, :65536].tobytes(), 'i1').reshape(-1, 512)
    s = np.frombuffer(b[:, 65536:65792].tobytes(), '>u2')
    same(tag, np.array_equal(c, codes) and np.array_equal(s, bits) and not b[:, 65792:].any())
class Lazy(dict):                     # decompress each npz member once
    def __missing__(s, k): s[k] = _z[k]; return s[k]
_z = z; z = Lazy()
for L, A in enumerate('ABCDE'):
    c = f'core.{L}.'
    for e in range(256): w4(f'{A}.expert{e}', get(f'{A}.expert{e}'), [c+p for p in ('gate', 'up', 'down')], unpack_pair, e)
    w4(A+'.qkv', join(A+r'\.qkv\.\d+'), [c+f'attention.{p}.weight' for p in 'qkv']); w4(A+'.o', join(A+r'\.o\.\d+'), [c+'attention.o.weight'])
    w4(A+'.shared', get(A+'.shared'), [c+f'shared.{p}.weight' for p in ('gate', 'up', 'down')])
    for p in range(2, z['route_offset'].shape[0]//5 + 1): w4(f'{A}{p}.adapter', get(f'{A}{p}.adapter'), [c+f'adapters.{p-2}.{q}.weight' for q in (0, 1)])
    w8(A+'.route', join(A+r'\.route\.\d+'), z[c+'router.weight.codes'], z[c+'router.weight.scales'])
for i, n in enumerate(('stem0', 'stem1', 'coda')):
    for k, t in D.items(): w4(f'{n}.{k}', join(rf'{n}\.{k}\.\d+'), [f'dense.{i}.{t}.weight'])
w4('refine', get('refine'), [f'wide.{p}.weight' for p in ('gate', 'up', 'down')])
w4('ngram.kv', join(r'ngram\.kv\.\d+'), ['engram.key.weight', 'engram.value.weight'])
if M.get('site2'): w4('ngram2.kv', join(r'ngram2\.kv\.\d+'), ['site2_key.weight', 'site2_value.weight'])
w8('head', join(r'head\.\d+'), emb['codes'], emb['scales'])
same('unread blocks: '+str(sorted(set(M['cart'])-used)[:5]), used == set(M['cart']))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from trainer_core.l1 import quant
x = (np.arange(-128, 128)+.5)/8.
const = {'silu.lut': np.rint(2048*x/(1+np.exp(-x))).astype('>i2').tobytes(), **{n: t.astype('>f4').tobytes() for n, t in zip(('rope.cos', 'rope.sin'), quant.rope_tables(128))}}
for n, r in M['resident'].items():
    raw = res[r['off']:r['off']+r['bytes']]
    if r['fmt'].startswith('const'):               # generated tables: no source tensor, so generate them again
        same(n, raw.tobytes() == const[n]); continue
    if r['fmt'] == 'dense-w4': w4(n, raw, [n])
    else: same(n, np.array_equal(np.frombuffer(raw.tobytes(), '>f4').reshape(r['shape']), z[n]))
for f, r in M['files'].items():                    # whole files: the checks above do not see bytes outside blocks, or a table that is gone
    same('file '+f, (O/f).exists() and hashlib.file_digest(open(O/f, 'rb'), 'sha256').hexdigest() == r['sha256'])
if (O/'engram_rows.bin').exists():
    same('engram rows', np.array_equal(np.memmap(O/'engram_rows.bin', '>f2', 'r').reshape(-1, z['engram.rows.weight'].shape[1]), z['engram.rows.weight']))
print(f"cart blocks read {len(used)}/{len(M['cart'])}, resident {len(M['resident'])}, sd {(O/'engram_rows.bin').exists()}, bad {len(bad)}", bad[:10])
sys.exit(bool(bad))

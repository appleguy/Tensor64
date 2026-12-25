#!/usr/bin/env python3
"""Decode every packed block with unpackers that do not call the packer, and require that the blocks
of each tensor cover it exactly once. Usage: readback_n1.py OUTDIR  (exit 0 = exact)"""
import hashlib, json, re, sys
from pathlib import Path
import numpy as np
from readback_n1_image import unpack_dense, unpack_pair, tiles_to_mat
from rows8 import sectors

O = Path(sys.argv[1]); M = json.load(open(O/'manifest.json')); z = np.load(M['export'])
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
def w8(tag, raw, codes, bits, *, pad_rows=False):
    rows = len(codes)
    blocks = (rows + 127) // 128
    if raw.size != blocks * 66048 or (rows % 128 and not pad_rows):
        same(tag + ':length', False)
        return
    packed = raw.reshape(blocks, 66048)
    stored_codes = np.frombuffer(packed[:, :65536].tobytes(), 'i1').reshape(-1, 512)
    stored_scales = np.frombuffer(packed[:, 65536:65792].tobytes(), '>u2')
    same(tag, np.array_equal(stored_codes[:rows], codes) and np.array_equal(stored_scales[:rows], bits))
    same(tag + ':padding', not (stored_codes[rows:].any() or stored_scales[rows:].any() or packed[:, 65792:].any()))

def attention_gate(name, segment, raw):
    key, fmt, shape = gate_segments[name]
    source = z[key]
    logical_shape = (8, 8, 512) if name == 'attention.gate_w8' else shape
    if segment['fmt'] != fmt or tuple(segment['shape']) != shape or source.shape != logical_shape:
        same(name + ':shape or format', False)
        return
    if name == 'attention.gate_w8':
        if raw.size != 8 * 4096:
            same(name + ':length', False)
            return
        # RSP lanes are 0,4,1,5,2,6,3,7. Recover logical head order.
        on_wire = raw.view(np.int8).reshape(8, 512, 8)
        logical = on_wire[:, :, [0, 2, 4, 6, 1, 3, 5, 7]].transpose(0, 2, 1)
        same(name, np.array_equal(logical, source))
    else:
        if name == 'attention.gate_sc':
            source = source.astype(np.uint16).view(np.float16).astype(np.float32) / 256
        same(name, raw.tobytes() == source.astype('>f4').tobytes())

def engram8(path, rows, row_bytes):
    if row_bytes != rows.shape[1] + 2 or row_bytes > 512:
        return False
    per_sector = 512 // row_bytes
    expected_size = ((len(rows) + per_sector - 1) // per_sector) * 512
    if path.stat().st_size != expected_size:
        return False
    stored = np.memmap(path, 'u1', 'r')
    # Compare whole sectors, including padding, without expanding the entire table.
    chunk_rows = per_sector << 15
    for first in range(0, len(rows), chunk_rows):
        expected = sectors(rows[first:first + chunk_rows].astype(np.float32)).reshape(-1)
        offset = first // per_sector * 512
        if not np.array_equal(stored[offset:offset + expected.size], expected):
            return False
    return True

class Lazy(dict):                     # decompress each npz member once
    def __missing__(s, k): s[k] = _z[k]; return s[k]
_z = z; z = Lazy()
gate_segments = {
    'attention.gate_w8': ('attention.gate.codes', 'gate-w8', (8, 4096)),
    'attention.gate_sc': ('attention.gate.scales', 'f32be', (8, 8)),
    'attention.gate_bias': ('attention.gate.bias', 'f32be', (8, 8)),
}
if any(name in M['resident'] or key in _z for name, (key, _, _) in gate_segments.items()):
    for name, (key, _, _) in gate_segments.items():
        same(name + ':missing gate tensor or segment', name in M['resident'] and key in _z)
for L, A in enumerate('ABCDE'):
    c = f'core.{L}.'
    routes = z[c+'router.weight.codes']
    pieces = z[c+'gate.codes'].shape[0]
    same(A+'.wide geometry', pieces == len(routes) * (2 * M.get('wide', 0) or 1))
    same(A+'.shared FFN width', z[c+'shared.gate.weight.codes'].shape[0] == M.get('shared_ffn', 128))
    for e in range(256): w4(f'{A}.expert{e}', get(f'{A}.expert{e}'), [c+p for p in ('gate', 'up', 'down')], unpack_pair, e)
    w4(A+'.qkv', join(A+r'\.qkv\.\d+'), [c+f'attention.{p}.weight' for p in 'qkv']); w4(A+'.o', join(A+r'\.o\.\d+'), [c+'attention.o.weight'])
    w4(A+'.shared', get(A+'.shared'), [c+f'shared.{p}.weight' for p in ('gate', 'up', 'down')])
    for p in range(2, z['route_offset'].shape[0]//5 + 1): w4(f'{A}{p}.adapter', get(f'{A}{p}.adapter'), [c+f'adapters.{p-2}.{q}.weight' for q in (0, 1)])
    w8(A+'.route', join(A+r'\.route\.\d+'), routes, z[c+'router.weight.scales'], pad_rows=True)
for i, n in enumerate(('stem0', 'stem1', 'coda')):
    for k, t in D.items(): w4(f'{n}.{k}', join(rf'{n}\.{k}\.\d+'), [f'dense.{i}.{t}.weight'])
w4('refine', get('refine'), [f'wide.{p}.weight' for p in ('gate', 'up', 'down')])
w4('ngram.kv', join(r'ngram\.kv\.\d+'), ['engram.key.weight', 'engram.value.weight'])
if M.get('site2'): w4('ngram2.kv', join(r'ngram2\.kv\.\d+'), ['site2_key.weight', 'site2_value.weight'])
if M.get('embed_from') or z['embedding.weight.scales'].shape != (2048,):
    with np.load(O/'embedding_w8.npz') as emb:
        w8('head', join(r'head\.\d+'), emb['codes'], emb['scales'])
else:
    w8('head', join(r'head\.\d+'), z['embedding.weight.codes'], z['embedding.weight.scales'])
same('unread blocks: '+str(sorted(set(M['cart'])-used)[:5]), used == set(M['cart']))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from trainer_core.l1 import quant
midpoints = np.arange(-128, 128) + .5
# The v1 manifest does not distinguish the original Q11 and current Q9 SiLU tables.
silu_tables = []
for step, scale in ((8, 2048), (2, 512)):
    x = midpoints / step
    silu_tables.append(np.rint(scale * x / (1 + np.exp(-x))).astype('>i2').tobytes())
const = {n: t.astype('>f4').tobytes() for n, t in zip(('rope.cos', 'rope.sin'), quant.rope_tables(128))}
for n, r in M['resident'].items():
    raw = res[r['off']:r['off']+r['bytes']]
    if n in gate_segments:
        if gate_segments[n][0] in _z:
            attention_gate(n, r, raw)
        continue
    if n == 'silu.lut':
        same(n, raw.tobytes() in silu_tables)
        continue
    if r['fmt'].startswith('const'):               # generated tables: no source tensor, so generate them again
        same(n, raw.tobytes() == const[n]); continue
    if r['fmt'] == 'dense-w4': w4(n, raw, [n])
    else: same(n, np.array_equal(np.frombuffer(raw.tobytes(), '>f4').reshape(r['shape']), z[n]))
for f, r in M['files'].items():                    # whole files: the checks above do not see bytes outside blocks, or a table that is gone
    same('file '+f, (O/f).exists() and hashlib.file_digest(open(O/f, 'rb'), 'sha256').hexdigest() == r['sha256'])
table = O/'engram_rows.bin'
if table.exists():
    rows = z['engram.rows.weight']
    if 'engram_row_bytes' in M:
        same('engram rows8', engram8(table, rows, M['engram_row_bytes']))
    else:
        same('engram rows', np.array_equal(np.memmap(table, '>f2', 'r').reshape(-1, rows.shape[1]), rows))
print(f"cart blocks read {len(used)}/{len(M['cart'])}, resident {len(M['resident'])}, sd {(O/'engram_rows.bin').exists()}, bad {len(bad)}", bad[:10])
sys.exit(bool(bad))

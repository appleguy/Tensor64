#!/usr/bin/env python3
"""Pack an N1 export (role-1 npz schema) into cart image, resident segment, SD row table and manifest.

Cart offsets come only from an addressed W8-head plan. Usage:
  pack_n1.py EXPORT.npz OUTDIR [--plan P.addr.json] [--embed CKPT.pt] [--no-sd]
--embed quantizes the tied embedding to per-row W8 from the float checkpoint when the npz only has W4.
Layouts: DENSE/PAIR tiles as TILE-TABLE.md. W8 block = 128 rows: int8 codes row-major [128][512],
128 u16BE binary16 row scales, 256 B zero (the row order rsp_route.S already streams)."""
import argparse, hashlib, json, re, sys
from pathlib import Path
import numpy as np
import build_n1_image as B

PLAN = B.R/'unified-planner-20261217/display320-20261218/run-m19/out/k32x3keep0-r47.5-measured19-w8head-m32.addr.json'
FLOATS = ('attention_gain', 'ffn_gain', 'reread_gain', 'final_gain', 'route_offset', 'engram.filter')
W8BLK = 66048
BASE = 0x200000                       # plan offsets are relative to the end of the 2 MiB program area


def w8_blocks(codes, bits):
    rows, cols = codes.shape
    assert cols == 512 and rows % 128 == 0 and codes.dtype == np.int8 and bits.shape == (rows,)
    out = np.zeros((rows//128, W8BLK), 'u1')
    out[:, :65536] = codes.view('u1').reshape(-1, 65536)
    out[:, 65536:65792] = bits.astype('>u2').view('u1').reshape(-1, 256)
    return out


def load(npz, embed):
    s = B.Src.__new__(B.Src); s.z = {k: v for k, v in ((k, npz[k]) for k in npz.files if k != 'engram.rows.weight')}; s.cache = {}
    if embed:
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from trainer_core.l1 import quant
        ck = torch.load(embed, map_location='cpu', mmap=True, weights_only=True)
        q = quant.quantize_w8(ck['model']['embedding.weight'].float().numpy())
        s.z['embedding.weight.codes'], s.z['embedding.weight.scales'] = q.codes, q.scales
    if s.z['embedding.weight.scales'].shape != (2048,):
        raise SystemExit('embedding is not per-row W8; pass --embed CKPT.pt')
    return s


def block(src, name):
    m = re.fullmatch(r'(?:([A-E])\.route|head)\.(\d+)', name)
    if m:
        base = f'core.{ord(m[1])-65}.router.weight' if m[1] else 'embedding.weight'
        if base not in src.cache:
            src.cache[base] = w8_blocks(src.z[base+'.codes'], src.z[base+'.scales'])
        return src.cache[base][int(m[2])]
    t = B.sel(src, name)
    if t is None:
        raise SystemExit('unmapped block '+name)
    return t.reshape(-1)


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('npz'); ap.add_argument('out', type=Path)
    ap.add_argument('--plan', type=Path, default=PLAN); ap.add_argument('--embed'); ap.add_argument('--no-sd', action='store_true')
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    side = Path(a.npz+'.json')
    if not side.exists() or sha(a.npz) not in side.read_text():
        raise SystemExit('export does not match the sha256 in '+str(side))
    npz = np.load(a.npz, allow_pickle=False); src = load(npz, a.embed)
    cart = {n: BASE+o for n, o in json.load(open(a.plan))['plan']['cart'].items()}
    blobs = {n: block(src, n) for n in cart}
    end = max(cart[n]+len(b) for n, b in blobs.items())
    if end > 0x4000000:
        raise SystemExit(f'image {end} B exceeds the 64 MiB cart')
    img = np.zeros(end, 'u1'); last = BASE; prev = 'program'
    for n in sorted(cart, key=cart.get):
        if cart[n] % 8:
            raise SystemExit('not 8-byte aligned: '+n)
        if cart[n] < last:
            raise SystemExit(f'overlap {prev} {n}')
        img[cart[n]:cart[n]+len(blobs[n])] = blobs[n]; last = cart[n]+len(blobs[n]); prev = n
    img.tofile(a.out/'cart.bin')
    res, seg = bytearray(), {}
    def put(name, arr, fmt):
        res.extend(bytes(-len(res) % 16)); b = arr.tobytes()
        seg[name] = dict(off=len(res), bytes=len(b), shape=list(arr.shape), fmt=fmt); res.extend(b)
    for L in range(5):
        put(f'core.{L}.up_shared', src.dense(f'core.{L}.up_shared'), 'dense-w4')
    for n in FLOATS:
        if not np.isfinite(src.z[n]).all():
            raise SystemExit('not finite: '+n)
        put(n, src.z[n].astype('>f4'), 'f32be')
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from trainer_core.l1 import quant
    from n1ref import LUT
    for n, t in zip(('rope.cos', 'rope.sin'), quant.rope_tables(128)): put(n, t.astype('>f4'), 'const-f32be')
    put('silu.lut', LUT.astype('>i2'), 'const-i16be')
    (a.out/'resident.bin').write_bytes(res)
    files = ['cart.bin', 'resident.bin']
    if not a.no_sd:
        npz['engram.rows.weight'].astype('>f2').tofile(a.out/'engram_rows.bin'); files.append('engram_rows.bin')
    man = dict(schema='t64-n1-image-v1', export=str(a.npz), export_sha256=sha(a.npz), embed_from=a.embed,
               plan=str(a.plan), plan_sha256=sha(a.plan), files={f: dict(bytes=(a.out/f).stat().st_size, sha256=sha(a.out/f)) for f in files},
               cart={n: [cart[n], len(blobs[n])] for n in cart}, resident=seg,
               embedding=dict(codes_sha256=hashlib.sha256(src.z['embedding.weight.codes'].tobytes()).hexdigest(),
                              scales_sha256=hashlib.sha256(src.z['embedding.weight.scales'].astype('<u2').tobytes()).hexdigest()))
    np.savez(a.out/'embedding_w8.npz', codes=src.z['embedding.weight.codes'], scales=src.z['embedding.weight.scales'])
    (a.out/'manifest.json').write_text(json.dumps(man))
    print(f"packed {len(cart)} blocks, cart {end} B, resident {len(res)} B, sd {'skipped' if a.no_sd else 'written'}")


if __name__ == '__main__':
    main()

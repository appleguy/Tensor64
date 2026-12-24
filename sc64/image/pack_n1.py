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
            c, s = src.z[base+'.codes'], src.z[base+'.scales']
            if m[1] and len(c) % 128:                             # 64 routed experts (256 wide): the kernel does 128 rows, the rest are
                c, s = np.pad(c, ((0, 128-len(c) % 128), (0, 0))), np.pad(s, (0, 128-len(s) % 128))     # zero and never looked at
            src.cache[base] = w8_blocks(c, s)
        return src.cache[base][int(m[2])]
    t = B.sel(src, name)
    if t is None:
        raise SystemExit('unmapped block '+name)
    return t.reshape(-1)


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def residual(z, halved):
    """Optional export arrays core.L.residual.*: a second 4-bit matrix set for a few 128-wide experts of layer L. experts [n] (0..127);
    gate|up|down .codes [2n, rows, cols], .scales [2n, cols/64, rows/8], .exp [2n]; entries 2i and 2i+1 are the halves of experts[i] as
    export_n1.halves() cuts them. A part that is absent is zero. -> {cart name: 41,280-byte block in the expert layout}"""
    out, parts = {}, (('gate', 64, 512), ('up', 32, 512), ('down', 512, 64))
    for L in range(5):
        pre = f'core.{L}.residual.'
        if not any(k.startswith(pre) for k in z):
            continue
        ids, have = z.get(pre+'experts'), [p for p, *_ in parts if pre+p+'.codes' in z]
        if not halved or ids is None or ids.ndim != 1 or not have:
            raise SystemExit(pre+': needs 128-wide experts as halves, an experts list and at least one of gate, up, down')
        ids = [int(e) for e in ids]
        if len(set(ids)) != len(ids) or not all(0 <= e < z[f'core.{L}.gate.codes'].shape[0]//2 for e in ids):
            raise SystemExit(f'{pre}experts: {ids} are not distinct expert numbers')
        for p in have:
            rows, cols = next((r, c) for q, r, c in parts if q == p)
            c, s, x = (z[pre+p+k] for k in ('.codes', '.scales', '.exp'))
            if (c.shape != (2*len(ids), rows, cols) or c.dtype != np.int8 or c.min() < -8 or c.max() > 7
                    or s.shape != (2*len(ids), cols//64, rows//8) or x.shape != (2*len(ids),)):
                raise SystemExit(f'{pre}{p}: codes {c.shape} {c.dtype}, scales {s.shape}, exp {x.shape}')
        for i, e in enumerate(ids):
            for h in (0, 1):
                tiles = [B.pair_tiles(*(z[pre+p+k][2*i+h] for k in ('.codes', '.scales', '.exp'))) if p in have else
                         B.pair_tiles(np.zeros((r, c), np.int8), np.zeros((c//64, r//8), np.uint16), 0) for p, r, c in parts]
                out[f'{"ABCDE"[L]}.expert{2*e+h}r'] = np.concatenate(tiles).reshape(-1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('npz'); ap.add_argument('out', type=Path)
    ap.add_argument('--plan', type=Path, default=PLAN); ap.add_argument('--embed'); ap.add_argument('--no-sd', action='store_true')
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    side = Path(a.npz+'.json')
    if not side.exists() or sha(a.npz) not in side.read_text():
        raise SystemExit('export does not match the sha256 in '+str(side))
    npz = np.load(a.npz, allow_pickle=False)
    src = load(npz, a.embed)
    cart = {n: BASE+o for n, o in json.load(open(a.plan))['plan']['cart'].items()}
    width = src.z['engram.filter'].shape[1] // 8                  # values per memory-table row
    wide = [f'ngram.kv.{i}' for i in range(width // 16)] if width != 32 else []
    for n in wide: cart.pop(n, None)
    per, odd = divmod(src.z['core.0.gate.codes'].shape[0], src.z['core.0.router.weight.codes'].shape[0])   # 2 or 4: 128- or 256-wide
    assert not odd and per in (1, 2, 4), 'experts per routed expert'                       # experts, stored as 256 pieces 64 wide
    if per > 1:
        for x in 'ABCDE': cart.pop(f'{x}.route.1')
    shw = src.z['core.0.shared.gate.weight.codes'].shape[0]
    big = [f'{x}.shared' for x in 'ABCDE'] if shw != 128 else []
    for n in big: cart.pop(n)
    site2, second = 0, []                                         # a second read of the table: 1 the same features, 2 values of its own in each row
    if any(n.startswith('site2') for n in npz.files):
        with npz.zip.open('engram.rows.weight.npy') as f:         # the shape only: the table is large
            np.lib.format.read_magic(f); across = np.lib.format.read_array_header_1_0(f)[0][1]
        site2 = {width: 1, 2 * width: 2}.get(across)
        if not site2:
            raise SystemExit(f'second read: table rows are {across} values, the first read uses {width}')
        second = [f'ngram2.kv.{i}' for i in range(src.z['site2_key.weight.codes'].shape[1] // 128)]
    passes = src.z['route_offset'].shape[0] // 5                  # core passes; a 4th brings one more adapter per layer
    extra = [f'{a}4.adapter' for a in 'ABCDE'] if passes == 4 else []
    blobs = {n: block(src, n) for n in cart}
    end = max(cart[n]+len(b) for n, b in blobs.items())
    end += -end % 8 if wide else 0
    for n in wide:          # the table's K and V matrices are wider: all their blocks together at the end, the console reads them as one
        cart[n] = end; blobs[n] = block(src, n); end += len(blobs[n])
    for n in big + extra:
        end += -end % 8; cart[n] = end; blobs[n] = block(src, n); end += len(blobs[n])
    for n in second:        # the second read's matrices: one piece at the end, no planned offset moves
        end += -end % 8; cart[n] = end; blobs[n] = block(src, n); end += len(blobs[n])
    for n, b in residual(src.z, per == 2).items():     # outlier experts' second set, after everything else; none: the image is as before
        end += -end % 8; cart[n] = end; blobs[n] = b; end += len(b)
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
    qk = [n for n in ('attention.q_norm', 'attention.k_norm') if n in src.z]     # QK-norm exports only; [stem0 stem1 core A-E coda][64]
    if qk:
        assert len(qk) == 2 and all(src.z[n].shape == (8, 64) and np.isfinite(src.z[n]).all() for n in qk), 'bad QK-norm weights'
        for n in qk: put(n, src.z[n].astype('>f4'), 'f32be')
    if 'attention.gate.codes' in src.z:   # attention gate exports only, [stem0 stem1 core A-E coda][8 heads]: codes in rsp_w8's lane order, scales over 256 (the input is at 2^8)
        c, sc, bias = (src.z[f'attention.gate.{k}'] for k in ('codes', 'scales', 'bias'))
        assert c.shape == (8, 8, 512) and c.dtype == np.int8 and sc.shape == bias.shape == (8, 8) and np.isfinite(bias).all(), 'bad gate weights'
        put('attention.gate_w8', c[:, [0, 4, 1, 5, 2, 6, 3, 7]].transpose(0, 2, 1).reshape(8, 4096).copy(), 'gate-w8')
        put('attention.gate_sc', (sc.astype(np.uint16).view(np.float16).astype(np.float32)/256).astype('>f4'), 'f32be')
        put('attention.gate_bias', bias.astype('>f4'), 'f32be')
    (a.out/'resident.bin').write_bytes(res)
    files = ['cart.bin', 'resident.bin']
    banks = json.loads(str(npz['meta']))['engram_hash']['banks']
    if not a.no_sd:
        rows = npz['engram.rows.weight']
        if len(rows) != sum(banks) or any(n & (n - 1) for n in banks):
            raise SystemExit(f'memory table has {len(rows)} rows, banks {banks}')
        rows.astype('>f2').tofile(a.out/'engram_rows.bin'); files.append('engram_rows.bin')
    man = dict(schema='t64-n1-image-v1', engram_bits=[n.bit_length() - 1 for n in banks], export=str(a.npz), export_sha256=sha(a.npz), embed_from=a.embed,
               plan=str(a.plan), plan_sha256=sha(a.plan), files={f: dict(bytes=(a.out/f).stat().st_size, sha256=sha(a.out/f)) for f in files},
               cart={n: [cart[n], len(blobs[n])] for n in cart}, resident=seg,
               embedding=dict(codes_sha256=hashlib.sha256(src.z['embedding.weight.codes'].tobytes()).hexdigest(),
                              scales_sha256=hashlib.sha256(src.z['embedding.weight.scales'].astype('<u2').tobytes()).hexdigest()))
    if width != 32: man['engram_width'] = width
    if site2: man['site2'] = site2
    if passes != 3: man['passes'] = passes
    topk = json.loads(str(npz['meta']))['config'].get('topk', 32) if 'meta' in npz.files else 32
    form = json.loads(str(npz['meta']))['config'].get('expert_form') if 'meta' in npz.files else None
    if isinstance(form, list) and round(form[1], 4) != 11.3185: man['expert_gain'] = float(form[1])   # the gain on the experts' sum, as trained
    if per > 1: man['wide'], topk = per//2, per*topk
    if shw != 128: man['shared_ffn'] = shw
    if topk != 32: man['topk'] = topk        # experts per visit; gen_map.py hands it to the decoder
    np.savez(a.out/'embedding_w8.npz', codes=src.z['embedding.weight.codes'], scales=src.z['embedding.weight.scales'])
    (a.out/'manifest.json').write_text(json.dumps(man))
    print(f"packed {len(cart)} blocks, cart {end} B, resident {len(res)} B, sd {'skipped' if a.no_sd else 'written'}")


if __name__ == '__main__':
    main()

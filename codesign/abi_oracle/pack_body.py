#!/usr/bin/env python3
"""Independent body pack check (t-train.17.6): quantize+tile-pack the SFT-A checkpoint's attention/shared-FFN/MoE-expert/
router/norm/step-embed/input-row tensors with our own packer and compare BYTE FOR BYTE with the build's weights_full.bin,
moe_experts.bin, g3_router.bin, g3_rows.bin, engram_norms.bin. Packer rule (same as head, see pack-check-report.txt):
per 8x64 tile fp32 step=absmax/7, q15 scale=rint(step*32768) clipped, code=clip(rint(w/step),-8,7).
usage: python3.11 pack_body.py [--ckpt PT] [--build DIR] [--json OUT]"""
import argparse, json, struct
from pathlib import Path
import numpy as np
import torch
F = np.float32
P = Path('/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom')

def pack(w, den=F(7), q15_of='step'):
    """w [rows,cols] -> (codes bytes, scales bytes) in the column-group-major 8x64 tile layout."""
    w = np.asarray(w, F); rows, cols = w.shape
    t = w.reshape(rows // 8, 8, cols // 64, 64)
    step = np.abs(t).max(axis=(1, 3)) / den                      # fp32 [rows/8, cols/64]
    q15 = np.clip(np.rint(step * F(32768)), 0, 32767).astype(np.int64)
    st = np.where(step == 0, F(1), step)[:, None, :, None]
    code = (np.clip(np.rint(t / st), -8, 7).astype(np.int64) + 8).reshape(rows, cols)
    r = np.arange(rows)[:, None]; c = np.arange(cols)[None, :]
    off = ((c // 64) * (rows // 8) + r // 8) * 256 + (c % 64 // 4) * 16 + (r % 8) * 2
    word = np.zeros(rows * cols // 4, np.int64)                   # one u16 per (r, c//4); two bytes at off, off+1
    wi = off // 2                                                 # offsets even; (r%8)*2 even
    np.add.at(word, wi, code << (4 * (c % 4)))
    b = np.zeros(rows * cols // 2, np.uint8); b[0::2] = word >> 8; b[1::2] = word & 255
    return b.tobytes(), q15.T.astype('>u2').tobytes()           # scales stored [col group][row tile]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', type=Path, default=P / 'final-e1.pt')
    ap.add_argument('--build', type=Path, default=Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2'))
    ap.add_argument('--json', type=Path); a = ap.parse_args()
    ck = torch.load(str(a.ckpt), map_location='cpu', weights_only=False, mmap=True); sd = ck.get('model', ck.get('model_state_dict', ck))
    g = lambda k: sd[k].float().numpy()
    blob = (a.build / 'oracle/weights_full.bin').read_bytes(); be = lambda p: int.from_bytes(blob[p:p + 4], 'big')
    n = be(8); ent = [(be(16 + 8 * i), be(20 + 8 * i)) for i in range(n)]; get = lambda i: blob[ent[i][0]:ent[i][0] + ent[i][1]]
    names = ['attn.q_proj', 'attn.k_proj', 'attn.v_proj', 'attn.o_proj', 'shared_ffn.gate_proj', 'shared_ffn.up_proj', 'shared_ffn.down_proj']
    res = {}; rec = lambda k, ok: res.setdefault(k, [0, 0]).__setitem__(slice(None), [res[k][0] + bool(ok), res[k][1] + 1])
    for l in range(10):
        for k, nm in enumerate(names):
            c, s = pack(g(f'blocks.{l}.{nm}.weight')); e = 2 * (l * 7 + k)
            rec('wfull_codes', c == get(e)); rec('wfull_scales', s == get(e + 1))
    e = 140 + 2
    f32be = lambda x: np.asarray(x, '>f4').tobytes()
    st = lambda key: np.stack([g(f'blocks.{l}.{key}.weight') for l in range(10)])
    rec('attn_norm', f32be(st('attn_norm')) == get(e)); rec('ffn_norm', f32be(st('ffn_norm')) == get(e + 1))
    rec('final_norm', f32be(g('final_norm.weight')) == get(e + 2))
    se = g('step_embed.weight'); rec('step_embed', f32be(se) == get(e + 3)[:se.size * 4] and len(get(e + 3)) == se.size * 4)
    # MoE bank
    bank = (a.build / 'oracle/moe_experts.bin').read_bytes(); al = lambda x: (x + 63) & ~63
    geom = []; o = 0
    for rows, cols in ((640, 512), (640, 512), (512, 640)):
        o = al(o); c0 = o; o += rows * cols // 2; o = al(o); s0 = o; o += rows // 8 * (cols // 64) * 2; geom.append((rows, cols, c0, s0))
    recsz = al(o); assert len(bank) == 16 + 100 * recsz and bank[:8] == b'T64MOEH1'
    for l in range(10):
        gu = g(f'blocks.{l}.experts.w_gate_up'); dn = g(f'blocks.{l}.experts.w_down')
        for ex in range(10):
            p = 16 + (l * 10 + ex) * recsz
            for i, w in enumerate((gu[ex][:, :640].T, gu[ex][:, 640:].T, dn[ex].T)):
                rows, cols, c0, s0 = geom[i]; c, s = pack(np.ascontiguousarray(w))
                rec('bank_codes', c == bank[p + c0:p + c0 + len(c)]); rec('bank_scales', s == bank[p + s0:p + s0 + len(s)])
    # router asset: default_h, early_norm, W[layer][expert][512]
    ra = (a.build / 'build/obj/fsroot/g3_router.bin').read_bytes()
    want = f32be(np.concatenate([g('lookahead.default_h'), g('lookahead.early_norm.weight')] + [g(f'routers.{l}.weight').reshape(-1) for l in range(10)]))
    rec('router_asset', want == ra)
    # input rows (g3_rows.bin): per token 256 B nibbles (low nibble = even col) + 8 BE q15 scales; per-64-col group scale=absmax/7?
    rows_b = (a.build / 'build/obj/fsroot/g3_rows.bin').read_bytes(); emb = g('embedding.weight')
    t = emb.reshape(-1, 8, 8, 64)                                   # [row tile, row in tile, col group, col]: 8x64 tile scale
    step = np.abs(t).max(axis=(1, 3)) / F(7); q15 = np.clip(np.rint(step * F(32768)), 0, 32767).astype(np.int64)   # [tiles, 8 groups]
    st_ = np.where(step == 0, F(1), step)[:, None, :, None]; code = (np.clip(np.rint(t / st_), -8, 7).astype(np.int64) + 8).reshape(-1, 512)
    nib = (code[:, 0::2] | (code[:, 1::2] << 4)).astype(np.uint8)
    mine = np.concatenate([nib, np.repeat(q15, 8, 0).astype('>u2').view(np.uint8).reshape(-1, 16)], 1)
    rec('input_rows', mine.tobytes() == rows_b)
    nr = (a.build / 'engram_norms.bin').read_bytes()
    rec('engram_norms', f32be(np.concatenate([g('engram.h_norm.weight'), g('engram.k_norm.weight')])) == nr)
    # Engram: fused K|V (k_proj rows then v_proj rows, same tile packer) and every touched bank row
    fu = (a.build / 'engram_kv_fused.bin').read_bytes(); c, s_ = pack(np.ascontiguousarray(np.concatenate([g('engram.k_proj.weight'), g('engram.v_proj.weight')])))
    rec('engram_fused_codes', c == fu[:262144]); rec('engram_fused_scales', s_ == fu[262144:262144 + 2048])
    import engram as E
    bk = np.memmap(P / 'exp-e1/sol11_bank.bin', np.uint8, 'r'); bank_ok = bank_n = bank_untouched = 0
    for j in range(8):
        tab = sd[f'engram.tables.{j}']; tch = sd[f'engram.touched{j}'].numpy()
        for c0 in range(0, tab.shape[0], 131072):
            t = tab[c0:c0 + 131072].float().numpy(); m = tch[c0:c0 + 131072]
            if not m.any(): bank_untouched += len(t); continue
            t = t[m]; ii = np.nonzero(m)[0] + c0
            sc = (np.abs(t).max(1) / F(7)).astype(np.float16); st = np.where(sc == 0, F(1), sc.astype(F))[:, None]
            code = np.clip(np.rint(t / st), -8, 7).astype(np.int64) + 8
            mine = np.concatenate([((code[:, 0::2] << 4) | code[:, 1::2]).astype(np.uint8), sc.astype('>f2').view(np.uint8).reshape(-1, 2)], 1)
            off = np.array([E.bank_offset(j, int(i)) for i in ii]); got = np.stack([bk[o_:o_ + 34] for o_ in off])
            bank_ok += int((mine == got).all(1).sum()); bank_n += len(t)
    res['engram_bank_touched_rows'] = [bank_ok, bank_n]
    out = {k: f'{v[0]}/{v[1]}' for k, v in res.items()}; print(json.dumps(out, indent=1))
    if a.json: a.json.write_text(json.dumps(out, indent=1) + '\n')
main()

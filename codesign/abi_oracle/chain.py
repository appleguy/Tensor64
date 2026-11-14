#!/usr/bin/env python3
"""Full-chain free-running oracle (t-train.17.6): input row -> 10 passes (step-embed, attention+KV, Engram after pass 0, shared FFN +
trained top-1 MoE routed by the previous position, mix) -> final norm -> head -> T75 sampler, pos 0..255, prompt ids teacher-forced
for pos<127... (pos 127 = last prompt id) then free-running winners. Nothing is read from the per-pass dumps except, with
--engram standin, the post-Engram x (kind 2) until the real Engram stage (t-train.17.5) is on main.
Compares per step: winner id, logits CRC, Engram-input (pre-Engram x) CRC vs expected-t75.txt, q6 CRC vs host_trace.txt.
usage: python3.11 chain.py [--engram standin] [--steps N] [--json OUT]"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent / 'dump'))
import oracle as o, engram, fp32, body_attn, ffn_moe as M, read_dump
F = np.float32
ROOT = Path('/Volumes/NVM/Tensor64-Private/working')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, default=ROOT / 'abi-oracle-dumps-20261113/run')
    ap.add_argument('--build', type=Path, default=Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2'))
    ap.add_argument('--rom', type=Path, default=ROOT / 'b-vi34-sft-rom')
    ap.add_argument('--engram', default='real', choices=['real', 'standin']); ap.add_argument('--steps', type=int, default=128)
    ap.add_argument('--prompt-json', type=Path, help='builder --prompts file (first prompt, 128 ids): predict a different prompt'); ap.add_argument('--predict', type=Path, help='write predicted rows (expected-t75.txt format) here; no expected/host compare')
    ap.add_argument('--json', type=Path); a = ap.parse_args()
    b = a.build; W = fp32.Weights((b / 'oracle/weights_full.bin').read_bytes()); ex = M.Experts(b / 'oracle/moe_experts.bin')
    router = M.load_router(b / 'build/obj/fsroot/g3_router.bin'); rows = (b / 'build/obj/fsroot/g3_rows.bin').read_bytes()
    hb = (a.rom / 'exp-e1/z3_head.bin').read_bytes()
    HA = o.decode_tiles(hb[:32768], hb[32768:33024], 128, 512); HB = o.decode_tiles(hb[33024:33024 + 1048576], hb[33024 + 1048576:], 16384, 128)
    pr = (b / 'oracle/prompts.bin').read_bytes(); tokens = [int.from_bytes(pr[20 + 2 * i:22 + 2 * i], 'big') for i in range(128)]
    if a.prompt_json: tokens = json.loads(a.prompt_json.read_text())['prompts'][0]['ids']; assert len(tokens) == 128
    expected = o.parse_expected((a.rom / 'expected-t75.txt').read_text())
    host = [dict(kv.split('=') for kv in ln.split()) for ln in (a.run / 'host_trace.txt').read_text().split('\n') if ln.startswith('step=')]
    lines = []
    x2 = {}
    for kind, pos, g, r, l, arr in read_dump.records(a.run / 'trace.bin'):
        if kind == 2: x2[pos] = arr.copy()
    est = engram.EngramState(np.memmap(a.rom / 'exp-e1/sol11_bank.bin', np.uint8, 'r'), (b / 'engram_kv_fused.bin').read_bytes(), (b / 'engram_norms.bin').read_bytes())
    sampler = o.T75(); sampler.observe(tokens)
    kvs = [body_attn.KV() for _ in range(10)]
    ids, gate, _ = M.route(router, None, True)           # route for pos 0 = default_h
    rep = []; nbad = 0
    for pos in range(127 + a.steps):
        x = fp32.input_row(rows, tokens[pos]); nids, ngate = None, None
        for p in range(20):
            g, r, l = p // 4, p % 4 // 2, p % 2; layer = g * 2 + l
            xa = body_attn.attn_pass(W, kvs[layer], layer, x + W.step_embed[p], pos, r == 0)
            n_act, n_sc = fp32.norm_quant(xa, W.ffn_norm[layer])
            gt = fp32.gemv_f32(*W.w[layer][4], n_act, n_sc); up = fp32.gemv_f32(*W.w[layer][5], n_act, n_sc)
            sh = fp32.gemv_f32(*W.w[layer][6], *o.quantize_act(M.swiglu(gt, up)))
            if layer == 0 and r == 0 and l == 0:
                nids, ngate, _ = M.route(router, (xa + sh).astype(F), False)
            rt = M.routed_ffn(None, ex, layer, int(ids[layer]), (n_act, n_sc))
            x = M.mix(xa, sh, rt, gate[layer])
            if p == 0:
                pre = x.copy()
                if a.engram == 'standin': x = x2[pos].copy(); ekv = None            # teacher-forced post-Engram x
                else:
                    rows_e, _ = engram.lookup_rows(est, tokens, pos); x, eq6, _ = engram.engram_mix(pre, rows_e, est)
                    ekv = [f'{o.crc_i32be(eq6[:512]):08x}', f'{o.crc_i32be(eq6[512:]):08x}']
                post_crc = f'{o.crc_f32be(x):08x}'
        ids, gate = nids, ngate
        if pos < 127: continue
        step = pos - 127
        act, sc = o.rmsnorm_quant(x, W.final_norm); q6, sc2 = o.rank_head(HA, HB, act, sc)
        logits = o.q6_to_f(q6, sc2); win = sampler.select(q6); sampler.observe([win])
        if a.predict:
            lines.append(f"{step} {tokens[pos]} {win} {o.crc_f32be(logits):08x} {o.crc_f32be(pre):08x} {ekv[0]} {ekv[1]} {post_crc} 0"); tokens.append(win); print(lines[-1], flush=True); continue
        e = expected[step]; h = host[step]
        res = dict(step=step, input=tokens[pos], winner=win, win_ok=win == e[2], logits_crc=f'{o.crc_f32be(logits):08x}',
                   logits_ok=f'{o.crc_f32be(logits):08x}' == e[3][0], pre_engram_ok=f'{o.crc_f32be(pre):08x}' == e[3][1],
                   engram_ok=(a.engram == 'standin') or (ekv == e[3][2:4] and post_crc == e[3][4]),
                   q6_ok=f'{o.crc_i32be(q6):08x}' == h['q6_crc'])
        rep.append(res); nbad += not all(res[k] for k in ('win_ok', 'logits_ok', 'pre_engram_ok', 'engram_ok', 'q6_ok'))
        tokens.append(win)
        print(res if not all(res[k] for k in ('win_ok', 'logits_ok', 'pre_engram_ok', 'engram_ok', 'q6_ok')) else step, flush=True)
    if a.predict: a.predict.write_text('\n'.join(lines) + '\n'); return
    summ = {k: sum(r[k] for r in rep) for k in ('win_ok', 'logits_ok', 'pre_engram_ok', 'engram_ok', 'q6_ok')}
    out = dict(engram=a.engram, steps=len(rep), **summ, first_bad=[r for r in rep if not all(r[k] for k in summ)][:3])
    print(json.dumps(out)); a.json and a.json.write_text(json.dumps(out, indent=1) + '\n')

main()

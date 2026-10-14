#!/usr/bin/env python3
"""INT4 export-parity gate: N64-arithmetic simulator vs PyTorch QAT fake-quant model.

Reports (a) free-running greedy token agreement, (b) teacher-forced logit error and top-1
agreement along the simulator's own token stream, (c) a divergence attribution that adds the
N64 error sources to the torch model one at a time (Q0.15 scales, 13-bit activations, INT8 KV).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.t64_quality.e2e_decoder_v1 import blobfmt as B  # noqa: E402
from experiments.t64_quality.e2e_decoder_v1.sim_e2e_v1 import Model, Decoder, generate  # noqa: E402
from experiments.t64_quality.t64cs_hybrid import build_model  # noqa: E402

torch.set_grad_enabled(False)


def torch_model(ckpt):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = build_model(ck["arch_config"]); m.load_state_dict(ck["model_state_dict"], strict=True)
    m.enable_qat(True); m.eval()
    return m


def quant_act(x):  # dynamic per-vector 13-bit, as rb_prepare
    amax = x.abs().amax(-1, keepdim=True).clamp_min(1e-8)
    s = amax / 8191.0
    return torch.clamp(torch.round(x / s), -8191, 8191) * s


def quant_kv(x):  # per token per head symmetric int8 (+-127)
    amax = x.abs().amax(-1, keepdim=True).clamp_min(1e-8)
    s = amax / 127.0
    return torch.clamp(torch.round(x / s), -127, 127) * s


def ablation_forward(model, blob_model, ids, q15=False, act=False, kv8=False, attn_q=False):
    """Float32 re-implementation of the decoder with switchable N64 error sources."""
    cfg = model.cfg
    def W(l, m):
        if not q15:
            from experiments.t64_quality.model import fake_quantize_tile_int4 as fq
            blk = model.blocks[l]
            t = {"wq": blk.attn.q_proj, "wk": blk.attn.k_proj, "wv": blk.attn.v_proj, "wo": blk.attn.o_proj,
                 "wg": blk.shared_ffn.gate_proj, "wu": blk.shared_ffn.up_proj, "wd": blk.shared_ffn.down_proj}[m]
            return fq(t.weight)
        M = blob_model.w[l][m]
        return torch.from_numpy((M.codes.astype(np.float32).reshape(M.rows, M.g, 64) * M.scale_f[:, :, None]).reshape(M.rows, M.cols))
    if q15:
        M = blob_model.emb
        emb = torch.from_numpy((M.codes.astype(np.float32).reshape(M.rows, M.g, 64) * M.scale_f[:, :, None]).reshape(M.rows, M.cols))
    else:
        from experiments.t64_quality.model import fake_quantize_tile_int4 as fq
        emb = fq(model.embedding.weight)
    lin = lambda x, w: F.linear(quant_act(x) if act else x, w)
    x = F.embedding(torch.tensor(ids)[None], emb)
    s = x.shape[1]
    cos, sin = model.rope(s, x.device)
    from experiments.t64_quality.model import apply_rotary_pos_emb
    kvc = {}
    for r in range(cfg.loops):
        for l in range(3):
            blk = model.blocks[l]
            x = x + model.step_embed.weight[r * 3 + l]
            h = blk.attn_norm(x)
            q = lin(h, W(l, "wq")).view(1, s, 8, 64).transpose(1, 2)
            if r == 0:
                k = lin(h, W(l, "wk")).view(1, s, 2, 64).transpose(1, 2)
                v = lin(h, W(l, "wv")).view(1, s, 2, 64).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                if kv8: k, v = quant_kv(k), quant_kv(v)
                kvc[l] = (k, v)
            else:
                k, v = kvc[l]
                q, _ = apply_rotary_pos_emb(q, q[:, :1], cos, sin)
            if attn_q:
                qs = quant_act_head(q)
            else:
                qs = q
            o = F.scaled_dot_product_attention(qs, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1), is_causal=True)
            o = lin(o.transpose(1, 2).reshape(1, s, -1), W(l, "wo"))
            x = x + o
            h = blk.ffn_norm(x)
            ff = F.silu(lin(h, W(l, "wg"))) * lin(h, W(l, "wu"))
            x = x + lin(ff, W(l, "wd"))
    x = model.final_norm(x)
    return lin(x, emb)[0]


def quant_act_head(q):
    amax = q.abs().amax(-1, keepdim=True).clamp_min(1e-8)
    s = amax / 8191.0
    return torch.clamp(torch.round(q / s), -8191, 8191) * s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--blob", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--new", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tm = torch_model(a.checkpoint)
    bm = Model(a.blob); dec = Decoder(bm)
    P = json.loads(a.prompts.read_text())["prompts"]
    configs = {"torch_qat_ref": {}, "+q15_scales": dict(q15=True), "+q15+act13": dict(q15=True, act=True),
               "+q15+act13+kv8": dict(q15=True, act=True, kv8=True), "+all+query13": dict(q15=True, act=True, kv8=True, attn_q=True)}
    report = {"blob_sha256": bm.blob_sha256, "prompts": []}
    agg = {k: {"top1": 0, "n": 0, "max_abs": 0.0, "mean_abs": [], "kl": []} for k in ["sim"] + list(configs)}
    for p in P:
        ids = list(p["ids"]); n = a.new
        toks, crcs, lgs = generate(dec, ids, n, keep_logits=True)
        # free-running torch greedy
        seq = list(ids); ttoks = []
        for _ in range(n):
            lg = tm(torch.tensor(seq)[None])[0][0, -1]
            t = int(lg.argmax()); ttoks.append(t); seq.append(t)
        first_div = next((i for i in range(n) if toks[i] != ttoks[i]), None)
        agree_free = sum(1 for i in range(n) if toks[i] == ttoks[i])
        # teacher forcing along the simulator stream
        full = ids + toks[:-1]
        ref = tm(torch.tensor(full)[None])[0][0, len(ids) - 1:]  # n x V
        simlg = torch.from_numpy(np.stack(lgs))
        def stats(lg, key):
            err = (lg - ref).abs()
            top1 = int((lg.argmax(-1) == ref.argmax(-1)).sum())
            kl = F.kl_div(F.log_softmax(lg, -1), F.log_softmax(ref, -1), log_target=True, reduction="none").sum(-1)
            d = agg[key]; d["top1"] += top1; d["n"] += n; d["max_abs"] = max(d["max_abs"], float(err.max()))
            d["mean_abs"].append(float(err.mean())); d["kl"].append(float(kl.mean()))
            return {"top1_agree": top1, "max_abs_logit_err": float(err.max()), "mean_abs_logit_err": float(err.mean()), "mean_kl_ref_to_cand": float(kl.mean())}
        entry = {"name": p["name"], "sim_tokens": toks, "torch_tokens": ttoks, "free_run_agree": agree_free,
                 "first_divergence_index": first_div, "teacher_forced": {"sim": stats(simlg, "sim")}}
        for name, kw in configs.items():
            ab = ablation_forward(tm, bm, full, **kw)[len(ids) - 1:]
            entry["teacher_forced"][name] = stats(ab, name)
        report["prompts"].append(entry)
        print(p["name"], "free-run agree", agree_free, "/", n, "first div", first_div, "TF top1 sim", entry["teacher_forced"]["sim"]["top1_agree"], flush=True)
    for k, d in agg.items():
        d["top1_rate"] = d["top1"] / d["n"]; d["mean_abs"] = float(np.mean(d["mean_abs"])); d["kl"] = float(np.mean(d["kl"]))
    report["aggregate_teacher_forced"] = agg
    tot = sum(e["free_run_agree"] for e in report["prompts"]); N = a.new * len(P)
    report["aggregate_free_run_agree"] = f"{tot}/{N}"
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: {x: v for x, v in d.items()} for k, d in agg.items()}, indent=1)); print("free run", tot, N)


if __name__ == "__main__":
    main()

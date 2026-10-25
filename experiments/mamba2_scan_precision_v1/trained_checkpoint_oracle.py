#!/usr/bin/env python3
"""Same int16 scan-arithmetic oracle (scan_precision.py) on the scan inputs of a TRAINED Mamba2 checkpoint (CPU).

Captures x (post conv+silu), raw dt, A, dt_bias, B, C at every layer's chunk-scan call of the public mamba2-130m
(24 layers, 24 heads x 64, N 128, 1 group) on text windows from this repo's own docs, then runs the float64 reference and the
overlay arithmetic per layer. Checkpoint: AntonV/mamba2-130m-hf (safetensors) fetched to a tmp dir, never committed.
Usage: trained_checkpoint_oracle.py MODEL_DIR --out RESULT.json [--windows 4] [--ctx 256]
"""
import argparse, json, hashlib, sys
import numpy as np, torch
import scan_precision as sp
import transformers.models.mamba2.modeling_mamba2 as M
from transformers import AutoTokenizer, Mamba2ForCausalLM

DOCS = ["docs/USER_REQUIREMENTS.md", "docs/CURRENT_PROGRAM_STATUS.md", "docs/PHYSICAL_N64_BENCHMARK_LADDER.md", "docs/REPOSITORY_WORKFLOW.md",
        "docs/PORTFOLIO_LANES.md", "AGENTS.md"]
REPO = "/Volumes/NVM/AI_Coding_Projects/Tensor64"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir"); ap.add_argument("--out", required=True)
    ap.add_argument("--windows", type=int, default=4); ap.add_argument("--ctx", type=int, default=256)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = Mamba2ForCausalLM.from_pretrained(a.model_dir, dtype=torch.float32).eval()
    captured = []
    orig = M.mamba2_chunk_scan

    def spy(hidden_states, dt, A, B, C, chunk_size, D=None, dt_bias=None, dt_softplus=False, dt_limit=(0.0, float("inf")), **kw):
        dtf = torch.nn.functional.softplus(dt + dt_bias.to(dt.dtype)) if dt_softplus else dt + dt_bias
        dtf = torch.clamp(dtf, min=dt_limit[0], max=dt_limit[1])
        captured.append(dict(x=hidden_states[0].double().numpy(), dt=dtf[0].double().numpy(), A=A.double().numpy(),
                             B=B[0, :, 0].double().numpy(), C=C[0, :, 0].double().numpy()))
        return orig(hidden_states, dt, A, B, C, chunk_size, D=D, dt_bias=dt_bias, dt_softplus=dt_softplus, dt_limit=dt_limit, **kw)

    M.mamba2_chunk_scan = spy
    texts = [open(f"{REPO}/{d}", encoding="utf-8").read() for d in DOCS]
    layers = {}
    for w in range(a.windows):
        ids = tok(texts[w % len(texts)], return_tensors="pt").input_ids[:, a.ctx * (w // len(texts)): a.ctx * (w // len(texts) + 1)]
        assert ids.shape[1] == a.ctx, (w, ids.shape)
        captured.clear()
        with torch.no_grad():
            model(ids)
        for li, cap in enumerate(captured):
            dt, A = cap["dt"], cap["A"]                              # (T,H), (H,)
            r = np.exp(dt * A[None, :])
            c = dt[:, :, None] * cap["x"]                            # (T,H,P)
            T, H, P = c.shape; N = cap["B"].shape[1]
            yf, hmax = sp.float_scan(r, c, cap["B"], cap["C"], H, P, N, T)
            SB = np.abs(cap["B"]).max()
            gap = (1 - r).mean(axis=0)
            rec = layers.setdefault(li, {"gap": [], "hdroom_bits": [], "err": {}})
            rec["gap"].append(gap.tolist())
            rec["hdroom_bits"].append(np.log2(np.maximum(hmax / np.maximum(SB * np.abs(c).max(axis=(0, 2)), 1e-30), 1e-30)).tolist())
            yc = sp.quantised_inputs_float(r, c, cap["B"], cap["C"], hmax, 1.0, H, P, N, T)
            rec["err"].setdefault("coef_only_m1", []).append([sp.rel_rms(yc[:, h], yf[:, h]) for h in range(H)])
            rec.setdefault("B_peak_over_rms", []).append(float(np.abs(cap["B"]).max() / np.sqrt(np.mean(cap["B"] ** 2))))
            rec.setdefault("C_peak_over_rms", []).append(float(np.abs(cap["C"]).max() / np.sqrt(np.mean(cap["C"] ** 2))))
            for tag, bits, mult, clip in (("i16_m1", 16, 1.0, None), ("i16_m0.5", 16, 0.5, None), ("i16_m0.25", 16, 0.25, None),
                                          ("i8_m1", 8, 1.0, None), ("i16_m1_clipBC8", 16, 1.0, 8.0), ("i16_m1_clipBC5", 16, 1.0, 5.0),
                                          ("w20_m1", 16, 1.0, None), ("w24_m1", 16, 1.0, None)):
                extra = {"w20_m1": 4, "w24_m1": 8}.get(tag, 0)
                yx, clips = sp.fixed_scan(r, c, cap["B"], cap["C"], hmax, mult, bits, H, P, N, T, clip, extra)
                errs = [sp.rel_rms(yx[:, h], yf[:, h]) for h in range(H)]
                rec["err"].setdefault(tag, []).append(errs)
        print("window", w, "done", flush=True)
    out = {"script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(), "model": a.model_dir, "ctx": a.ctx,
           "windows": a.windows, "docs": DOCS[:a.windows], "layers": layers}
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()

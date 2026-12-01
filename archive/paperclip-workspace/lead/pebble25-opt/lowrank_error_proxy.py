#!/usr/bin/env python3
"""Does an equal-byte low-rank + quantized-residual split beat plain GPTQ-6bit on the SAME
quantity GPTQ optimizes? Measured, not argued from the spectrum.

Follow-up to lowrank_spectrum_prescreen.py, which showed the Mamba2 spectra are nearly flat
(90 % energy needs ~424-464 of 608 directions). Energy alone is necessary-not-sufficient, so this
script measures the reconstruction quality directly on the real weights:

    err(Wq) = || (Wq - W) X ||_F / || W X ||_F        (activation-weighted, X from the harness
                                                       calibration set - the quantity GPTQ minimises)

and compares, at a byte budget no larger than plain 6-bit:
  (a) plain GPTQ group64 6-bit;
  (b) W = A + R, A = U_r S_r V_r^T truncated to the largest rank that fits, factors stored at
      8 bits with fp16 group-64 scales (the generous case), R quantized at the widest residual
      width that still fits (4 or 6 bits, the harness quantizer's only options besides 8);
  (c) same but factors stored fp16 (16 bits) - the byte-honest alternative.

Why (b)/(c) and not a 2-bit residual: `quantize_gptq_group64` supports bits in {4,6,8} only. My
first pre-screen priced 2-bit residuals; that configuration is not buildable with the existing
quantizer, so it is not evidence.

This is NOT the b-q9020 KL measurement and does not replace it: activation-weighted weight error
is a strong predictor, not the objective, and KL also sees error accumulation across layers. It is
a bounded screen that says whether a KL sweep has any chance, and it is measured rather than
assumed.

Host CPU only. No GPU, console, SC64, ROM, N64, or timing.
Usage: python3 lowrank_error_proxy.py [--out JSON]
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

WS = Path(__file__).resolve().parent
SRC = Path("/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble25-quality-20261121")
sys.path.insert(0, str(SRC))

import pebble25_mixed_quant as ex                                  # noqa: E402
from gptq_group64 import collect_activations, quantize_gptq_group64  # noqa: E402

torch.set_num_threads(4)

GROUP = 64
RANK_TRIES = (8, 16, 32, 48, 64, 96, 128, 160, 192, 256)


def quant_bytes(R: int, K: int, bits: int) -> int:
    groups = math.ceil(K / GROUP)
    return R * groups * GROUP * bits // 8 + R * groups * 2


def factor_bytes(R: int, K: int, r: int, bits: int) -> int:
    """U is R x r, V is K x r; group-64 scales along the rank dimension."""
    g = math.ceil(r / GROUP)
    return (R + K) * g * GROUP * bits // 8 + (R + K) * g * 2


def act_error(W: torch.Tensor, Wq: torch.Tensor, X: torch.Tensor) -> float:
    num = float(torch.linalg.matrix_norm((Wq - W) @ X.T))
    den = float(torch.linalg.matrix_norm(W @ X.T))
    return num / max(den, 1e-30)


def main() -> int:
    t0 = time.monotonic()
    out_path = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None

    model, tok, _cfg = ex.model_load()
    params = ex.matrices(model)
    targets = [n for n in params if n.endswith((".in_proj.weight", ".out_proj.weight"))]
    orig = {n: params[n].detach().float().clone() for n in params}

    cal = ex.teacher_cases(model, tok, ex.CALIBRATION)
    obs = collect_activations(model, cal, params)
    print(f"{len(targets)} target matrices, activations collected "
          f"({time.monotonic() - t0:.1f} s)", flush=True)

    rows = []
    for name in targets:
        W = orig[name]
        X = obs[name]
        R, K = W.shape
        base_b = quant_bytes(R, K, 6)

        deq6, _st, _ = quantize_gptq_group64(W, X, 6, damp_pct=0.01, return_storage=True)
        e6 = act_error(W, deq6, X)

        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        energy = S.pow(2).cumsum(0) / S.pow(2).sum()

        best = None
        attempts = []
        for fb, flabel in ((8, "8-bit factors"), (16, "fp16 factors")):
            for q in (6, 4):
                for r in RANK_TRIES:
                    if r > len(S):
                        continue
                    total = factor_bytes(R, K, r, fb) + quant_bytes(R, K, q)
                    if total > base_b:
                        continue
                    # largest fitting rank per (fb, q): keep the last one that fits
                    A = (U[:, :r] * S[:r]) @ Vh[:r, :]
                    resid = W - A
                    deqr, _k, _ = quantize_gptq_group64(resid, X, q, damp_pct=0.01,
                                                        return_storage=True)
                    recon = A + deqr
                    e = act_error(W, recon, X)
                    rec = {"factor_bits": fb, "residual_bits": q, "rank": r,
                           "total_bytes": total, "byte_ratio_vs_b6": total / base_b,
                           "energy_in_lowrank": float(energy[r - 1]),
                           "act_weighted_rel_error": e, "ratio_vs_plain6": e / e6}
                    attempts.append(rec)
                    if best is None or e < best["act_weighted_rel_error"]:
                        best = rec
        rows.append({
            "name": name, "shape": [R, K],
            "plain6_bytes": base_b,
            "plain6_act_weighted_rel_error": e6,
            "best_feasible_split": best,
            "delta_error_pct_vs_plain6": 100.0 * ((best["act_weighted_rel_error"] / e6) - 1.0) if best else None,
            "split_beats_plain6": bool(best and best["act_weighted_rel_error"] < e6),
            "attempts": attempts,
        })
        print(f"{name:34s} plain6 err {e6:.5f} | best split {best['factor_bits']}b-fac "
              f"q{best['residual_bits']} r{best['rank']} err {best['act_weighted_rel_error']:.5f} "
              f"({100.0 * (best['act_weighted_rel_error'] / e6 - 1.0):+.1f}% vs plain6) "
              f"bytes {100.0 * (best['total_bytes'] / base_b - 1.0):+.1f}%",
              flush=True)

    wins = [r for r in rows if r["split_beats_plain6"]]
    doc = {
        "schema": "t64.pebble25.lowrank_error_proxy.v1",
        "bead": "b-q9020",
        "seat": "tensor64-lead",
        "purpose": ("measured screen of the low-rank + quantized-residual split at equal-or-fewer "
                    "bytes than plain GPTQ-6bit, on the quantity GPTQ minimizes"),
        "evidence_class": ("HOST-STATIC measurement of weight-reconstruction error on the real "
                           "checkpoint; NOT a KL/argmax result, NOT a timing result"),
        "metric": "||(Wq - W) X||_F / ||W X||_F, X = harness calibration activations",
        "byte_model": ("plain B6 = group64 codes + fp16 scales; split = factors (8-bit or fp16, "
                       "group64 scales) + residual at 4 or 6 bits with its own scales; every "
                       "candidate must fit strictly within B6"),
        "matrices_beating_plain6": len(wins),
        "matrices_measured": len(rows),
        "verdict": ("low-rank split wins on NO matrix at equal bytes" if not wins else
                    f"split wins on {len(wins)}/{len(rows)} matrices - inspect"),
        "rows": rows,
        "wall_clock_host_cpu_s": round(time.monotonic() - t0, 1),
        "not_claimed": ["no KL, argmax or gate statistic - that is b-q9020's measurement",
                        "no GPU, console, SC64, ROM or N64 timing",
                        "weight error is a predictor of KL, not the objective"],
    }
    if out_path:
        out_path.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"\nverdict: {doc['verdict']}")
        print(f"wrote {out_path} ({doc['wall_clock_host_cpu_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

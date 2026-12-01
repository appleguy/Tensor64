#!/usr/bin/env python3
"""Bit-width error ladder on the 12 Mamba2 targets: is the low-rank split's loss the residual
width, or the low-rank part?

lowrank_error_proxy.py showed every equal-byte split is 2.3-3.2x worse than plain GPTQ-6bit, and
that 8-bit and fp16 factors give *identical* error. That points at the residual: a 6-bit residual
alone is already exactly the plain-6bit byte budget, so any factor bytes force the residual to
4 bits (the harness quantizer offers 4/6/8 only - there is no 5-bit).

This script measures plain 4-, 6- and 8-bit activation-weighted error on the same metric and the
same calibration activations. If plain-4bit is ~4x plain-6bit, then the split's 3.7x gap is fully
explained by the residual width, and the low-rank part is not merely insufficient - it is
irrelevant at ranks that fit. That turns "the split lost" into "the split cannot win at equal
bytes without a residual width the harness does not have".

Structural facts this pairs with (arithmetic, not measurement):
  * plain B6 = R*ceil(K/64)*64*6/8 + R*ceil(K/64)*2 is EXACTLY the cost of a 6-bit residual with
    no factors. So factors > 0 bytes force residual <= 4 bits, given {4,6,8}.
  * group-64 scales on the rank axis make factor storage jump in 64-column blocks, capping the
    feasible rank at 64 for a 608-wide matrix in this budget (r=65..128 costs twice the factor
    bytes and overshoots B6).

Host CPU only. No GPU, console, SC64, ROM, N64 or timing.
Usage: python3 bitwidth_error_ladder.py [--out JSON]
"""
from __future__ import annotations

import json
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
    orig = {n: params[n].detach().float().clone() for n in targets}

    cal = ex.teacher_cases(model, tok, ex.CALIBRATION)
    # collect_activations hooks every requested matrix and asserts full coverage (it always adds
    # the wte head hook), so it needs the whole matrix set even though only targets are scored.
    obs = collect_activations(model, cal, params)
    print(f"{len(targets)} targets, activations in {time.monotonic() - t0:.1f} s", flush=True)

    rows = []
    for name in targets:
        W, X = orig[name], obs[name]
        e = {}
        for bits in (4, 6, 8):
            deq, _st, _ = quantize_gptq_group64(W, X, bits, damp_pct=0.01, return_storage=True)
            e[bits] = act_error(W, deq, X)
        rows.append({
            "name": name, "shape": list(W.shape),
            "err_4bit": e[4], "err_6bit": e[6], "err_8bit": e[8],
            "ratio_4bit_vs_6bit": e[4] / e[6],
            "ratio_8bit_vs_6bit": e[8] / e[6],
        })
        print(f"{name:34s} e4 {e[4]:.5f}  e6 {e[6]:.5f}  e8 {e[8]:.5f}  "
              f"| 4/6 {e[4] / e[6]:.2f}x  8/6 {e[8] / e[6]:.2f}x", flush=True)

    import statistics as st
    r46 = [r["ratio_4bit_vs_6bit"] for r in rows]
    r86 = [r["ratio_8bit_vs_6bit"] for r in rows]

    doc = {
        "schema": "t64.pebble25.bitwidth_error_ladder.v1",
        "bead": "b-q9020",
        "seat": "tensor64-lead",
        "purpose": ("attribute the low-rank split's equal-byte loss to the residual bit width "
                    "rather than the low-rank part"),
        "evidence_class": ("HOST-STATIC measurement of weight-reconstruction error on the real "
                           "checkpoint; NOT a KL/argmax result, NOT a timing result"),
        "metric": "||(Wq - W) X||_F / ||W X||_F, X = harness calibration activations",
        "structural_facts": {
            "plain_B6_equals_6bit_residual_no_factors": True,
            "residual_widths_available": [4, 6, 8],
            "no_5bit_option": True,
            "rank_cap_for_608_wide_group64": 64,
        },
        "ratio_4bit_vs_6bit": {
            "min": min(r46), "median": st.median(r46), "max": max(r46),
            "mean": sum(r46) / len(r46),
        },
        "ratio_8bit_vs_6bit": {
            "min": min(r86), "median": st.median(r86), "max": max(r86),
            "mean": sum(r86) / len(r86),
        },
        "rows": rows,
        "wall_clock_host_cpu_s": round(time.monotonic() - t0, 1),
        "not_claimed": ["no KL, argmax or gate statistic", "no hardware timing or throughput",
                        "weight error predicts KL, it is not the objective"],
    }
    if out_path:
        out_path.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"\n4-bit is {st.median(r46):.2f}x 6-bit (median) across {len(rows)} matrices")
        print(f"wrote {out_path} ({doc['wall_clock_host_cpu_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

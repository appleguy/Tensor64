#!/usr/bin/env python3
"""Pre-screen: is there ANY headroom for a low-rank + quantized-residual split at equal bytes?

This is NOT the step-7 measurement (b-q9020). It is the cheap necessary condition that decides
whether that measurement is worth a seat-hours budget.

Argument
--------
Splitting a weight matrix W (R x K) as W = U_r S_r V_r^T + Resid, storing the two factors plus a
quantized residual, can only beat plain quantized W at equal bytes if the spectrum leaves a large
fraction of the energy in a few directions. Formally: the residual after rank r carries energy
E(r) = 1 - sum_{i<=r} s_i^2 / sum_i s_i^2. If E(r) is still ~0.5 at a rank whose factors cost a
meaningful slice of the matrix's byte budget, the split is paying factor bytes to remove residual
energy that quantization would have handled more cheaply.

The byte arithmetic is a NECESSARY condition, not a sufficient one: low bits on the residual and
low bits on the factors both cost, and GPTQ's per-group scales exploit channel structure the SVD
does not. A promising E(r) can still lose, and a flat E(r) cannot win. That is the point of the
screen - it rules out, it never rules in.

Equal-byte budget, from the existing ledger convention (group 64, FP16 per-group scale):
    plain B6 = R*ceil(K/64)*64*6/8 + R*ceil(K/64)*2
    split    = U_r R*r*bu/8 + V_r K*r*bv/8  (+ scales) + residual at bq bits with its own scales
so I report, for the residual width that keeps the SAME total bytes, the minimum energy in the
low-rank part that would be needed before the split is even arithmetically plausible.

Host CPU, reads the real public checkpoint, no GPU, no training, no KL, no timing.
Usage: python3 lowrank_spectrum_prescreen.py [--out JSON]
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

import pebble25_mixed_quant as ex  # noqa: E402

torch.set_num_threads(4)

RANKS = (8, 16, 32, 64, 96, 128, 192, 256)
GROUP = 64


def codes_B(R: int, K: int, bits: int) -> int:
    groups = math.ceil(K / GROUP)
    return R * groups * GROUP * bits // 8 + R * groups * 2


def main() -> int:
    t0 = time.monotonic()
    out_path = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None

    model, _tok, _cfg = ex.model_load()
    params = ex.matrices(model)
    want = {n: p for n, p in params.items()
            if any(s in n for s in (".in_proj.weight", ".out_proj.weight",
                                    ".wqkv.weight", ".wo.weight", ".fc1.weight", ".fc2.weight"))
            or n == "wte.weight"}
    print(f"{len(want)} matrices, loaded in {time.monotonic() - t0:.1f} s", flush=True)

    rows = []
    for name, w in want.items():
        W = w.detach().float()
        R, K = W.shape
        s = torch.linalg.svdvals(W)
        energy = s.pow(2)
        total = float(energy.sum())
        cum = torch.cumsum(energy, 0) / total
        frac = {r: float(cum[min(r, len(s)) - 1]) for r in RANKS}

        b6 = codes_B(R, K, 6)
        # For each rank and each residual width, what fraction of bytes the factors consume.
        budget = {}
        for q in (2, 3, 4, 5, 6):
            for r in RANKS:
                if r > min(R, K):
                    continue
                factor_B = r * math.ceil(K / GROUP) * GROUP * 8 // 8 + r * math.ceil(K / GROUP) * 2
                factor_B += r * math.ceil(R / GROUP) * GROUP * 8 // 8 + r * math.ceil(R / GROUP) * 2
                resid = codes_B(R, K, q)
                budget[f"q{q}_r{r}"] = {
                    "total_B": factor_B + resid,
                    "ratio_vs_b6": (factor_B + resid) / b6,
                    "energy_in_lowrank": frac[r],
                }
        # The most favourable equal-byte split: the one whose total is closest to B6 from below,
        # since a split spending FEWER bytes than B6 gets to claim a byte win too.
        feasible = {k: v for k, v in budget.items() if v["ratio_vs_b6"] <= 1.0}
        best = max(feasible.items(), key=lambda kv: kv[1]["energy_in_lowrank"]) if feasible else None

        row = {
            "name": name, "shape": [R, K], "rank_max": int(min(R, K)),
            "b6_codes_B": b6,
            "spectrum": {
                "s1": float(s[0]),
                "s_median": float(s[len(s) // 2]),
                "s_last": float(s[-1]),
                "effective_rank_90pct": int(torch.searchsorted(cum, torch.tensor(0.90)).item()) + 1,
                "effective_rank_95pct": int(torch.searchsorted(cum, torch.tensor(0.95)).item()) + 1,
                "effective_rank_99pct": int(torch.searchsorted(cum, torch.tensor(0.99)).item()) + 1,
                "energy_at_rank": {str(r): frac[r] for r in RANKS},
                "flatness_first_to_last_db": float(20 * torch.log10(s[0] / s[-1])),
            },
            "best_equal_or_under_byte_split": None if best is None else {
                "config": best[0], **best[1],
                "residual_energy_fraction": 1.0 - best[1]["energy_in_lowrank"],
            },
            "any_split_under_b6_bytes": bool(feasible),
        }
        rows.append(row)
        e = row["spectrum"]
        b = row["best_equal_or_under_byte_split"]
        print(f"{name:34s} {R}x{K} r_eff90 {e['effective_rank_90pct']:>3} "
              f"r_eff99 {e['effective_rank_99pct']:>3} "
              f"E64 {e['energy_at_rank']['64']:.3f} E128 {e['energy_at_rank']['128']:.3f} "
              f"| best<=B6: " + (f"{b['config']} energy {b['energy_in_lowrank']:.3f}" if b else "none"),
              flush=True)

    doc = {
        "schema": "t64.pebble25.lowrank_spectrum_prescreen.v1",
        "bead": "b-q9020",
        "seat": "tensor64-lead",
        "purpose": ("necessary-condition pre-screen for the low-rank + quantized-residual split; "
                    "decides whether the b-q9020 KL measurement has any headroom before spending it"),
        "evidence_class": ("HOST-STATIC arithmetic on the real public checkpoint weights; NOT a "
                           "fidelity result, NOT a KL measurement, NOT a timing result"),
        "checkpoint_revision": "9abce57d0017d9eb2f344579edf7bd09a61e6b0f",
        "byte_model": ("plain B6 = codes + FP16 group-64 scales; split = fp16 factors + residual at "
                       "q bits with its own group-64 scales; equal-bytes means total <= plain B6"),
        "warning": ("energy fraction is necessary, never sufficient: GPTQ exploits channel structure "
                    "the SVD does not, so a promising E(r) can still lose to plain quantization"),
        "matrices": rows,
        "wall_clock_host_cpu_s": round(time.monotonic() - t0, 1),
        "not_claimed": ["no KL/argmax/fidelity", "no GPU, console, SC64, ROM or N64 timing",
                        "energy fraction does not predict KL gain"],
    }
    if out_path:
        out_path.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote {out_path} ({doc['wall_clock_host_cpu_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

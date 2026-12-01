#!/usr/bin/env python3
"""Pebble-25M: run the allocation search against the *top-1* objective instead of KL.

Why this exists. `pebble25_mixed_alloc_probe.py` chose its allocations to minimise mean
KL, and those allocations turned out to lose argmaxes versus uniform W5 while beating it
on KL. That is enough to say "KL-chosen allocations do not help a top-1 criterion", and it
is NOT enough to say "no allocation helps a top-1 criterion" - the search never optimised
that objective. This closes the other half.

Objective:  misses + lambda * payload_MB, where misses = positions whose argmax differs
from the FP32 reference on the **search** half. lambda is in misses-per-MB, so it is
directly interpretable: lambda = 0.5 means "one more correct argmax is worth 2 MB".

The question it must answer: **is there any policy at or below uniform W5's 16,619,400 B
that reaches uniform W5's 89/96 argmax on the held-out half?** If yes, a top-1 criterion
also has an optimisation answer and the lane does not dead-end at "use a bigger uniform
width". If no, that dead-end is measured rather than assumed.

Same predeclared 4/4 prompt split as the KL search: search on panel 0,2,4,6, report on
1,3,5,7, report never used in the search. Same harness, same pinned checkpoint.

Host CPU only. No GPU, console, SC64, admission, ROM, timing or N64 claim.

Usage: python3 pebble25_alloc_top1.py [--out JSON] [--lambdas 0.05,0.2,0.5,2.0]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

WS = Path(__file__).resolve().parent
SRC = Path("/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble25-quality-20261121")
sys.path.insert(0, str(WS))
sys.path.insert(1, str(SRC))

import pebble25_mixed_quant as ex                                  # noqa: E402
from gptq_group64 import collect_activations, quantize_gptq_group64  # noqa: E402
from pebble25_mixed_alloc_probe import (PANEL, SEARCH_IDX, REPORT_IDX,   # noqa: E402
                                        WIDTHS, N_NEW, kl_bits, greedy_decode,
                                        aligned_rows)

torch.set_num_threads(4)

MAX_PASSES = 3
START_BITS = 5          # start the descent at uniform W5, not W4: W4 is far from the
                        # accuracy end of the trade and wastes passes walking back up


def main() -> int:
    t0 = time.monotonic()
    out_path = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
    lambdas = [0.05, 0.2, 0.5, 2.0]
    if "--lambdas" in sys.argv:
        lambdas = [float(x) for x in sys.argv[sys.argv.index("--lambdas") + 1].split(",")]

    model, tok, cfg = ex.model_load()
    params = ex.matrices(model)
    names = list(params)
    orig = {n: p.detach().float().clone() for n, p in params.items()}
    cal = ex.teacher_cases(model, tok, ex.CALIBRATION)
    obs = collect_activations(model, cal, params)
    quant: dict[tuple[str, int], tuple] = {}
    for name, w in orig.items():
        for bits in WIDTHS:
            deq, stat, _s = quantize_gptq_group64(w, obs[name], bits, damp_pct=0.01,
                                                  return_storage=True)
            quant[(name, bits)] = (deq, stat)
    print(f"quantized ({time.monotonic() - t0:.1f} s)", flush=True)

    runs = [greedy_decode(model, tok, text, params, orig, quant, 32) for _k, text in PANEL]
    cases = [{"input_tokens": torch.tensor([r["ids"] + r["tokens"]], dtype=torch.long),
              "start_index": len(r["ids"]) - 1} for r in runs]
    fp32 = {n: 32 for n in names}
    ref = aligned_rows(model, cases, params, orig, quant, fp32)
    print(f"references built ({time.monotonic() - t0:.1f} s)", flush=True)

    cache: dict[tuple, dict] = {}

    def evaluate(policy: dict[str, int], idx: list[int], tag: str) -> dict:
        key = (tag, tuple(policy[n] for n in names))
        if key in cache:
            return cache[key]
        sub = [cases[i] for i in idx]
        sub_ref = [ref[i] for i in idx]
        rows = aligned_rows(model, sub, params, orig, quant, policy)
        kls, match = [], []
        for ci in range(len(sub)):
            for s in range(N_NEW):
                kls.append(kl_bits(sub_ref[ci][s], rows[ci][s]))
                match.append(int(sub_ref[ci][s].argmax() == rows[ci][s].argmax()))
        out = {"mean_KL_bits": float(np.mean(kls)), "argmax_match_rate": float(np.mean(match)),
               "argmax_matches": int(sum(match)), "misses": int(len(match) - sum(match)),
               "positions": len(kls),
               "payload_bytes": ex.policy_bytes(orig, quant, policy)}
        cache[key] = out
        return out

    full_idx = list(range(len(PANEL)))

    # guard: uniform argmax counts must match the KL probe's receipt on both halves
    alloc = json.loads((WS / "PEBBLE25_MIXED_ALLOC.json").read_text())
    uniform = {}
    problems = []
    for label, bits in (("W8", 8), ("W6", 6), ("W5", 5), ("W4", 4)):
        pol = {n: bits for n in names}
        uniform[label] = {"report": evaluate(pol, REPORT_IDX, "report"),
                          "full": evaluate(pol, full_idx, "full")}
        want = alloc["uniform"]["report_96"][label]["argmax_matches"]
        got = uniform[label]["report"]["argmax_matches"]
        want_kl = alloc["uniform"]["report_96"][label]["mean_KL_bits"]
        got_kl = uniform[label]["report"]["mean_KL_bits"]
        print(f"uniform {label}: report top1 {got}/96 (receipt {want}) KL {got_kl:.6g} "
              f"(receipt {want_kl:.6g}) payload {uniform[label]['report']['payload_bytes']:,} B",
              flush=True)
        if got != want:
            problems.append({"guard": "uniform argmax reproduction", "width": label,
                             "receipt": want, "got": got})
        if abs(got_kl - want_kl) > 1e-9 * max(1.0, abs(want_kl)):
            problems.append({"guard": "uniform KL reproduction", "width": label,
                             "receipt": want_kl, "got": got_kl})
    if problems:
        print("GUARD FAILURE:", json.dumps(problems, indent=2), flush=True)
        return 1
    print("guard: all four uniform widths reproduce the receipt's held-out top-1 and KL",
          flush=True)

    w5_bytes = uniform["W5"]["report"]["payload_bytes"]
    w5_top1 = uniform["W5"]["report"]["argmax_matches"]

    # --- coordinate descent on misses + lambda * MB, search half only
    policies: list[dict] = []
    for lam in lambdas:
        state = {n: START_BITS for n in names}
        cur = evaluate(state, SEARCH_IDX, "search")
        passes = 0
        while passes < MAX_PASSES:
            passes += 1
            improved = False
            for name in names:
                for bits in WIDTHS:
                    if bits == state[name]:
                        continue
                    trial = dict(state)
                    trial[name] = bits
                    ev = evaluate(trial, SEARCH_IDX, "search")
                    if (ev["misses"] + lam * ev["payload_bytes"] / 1e6
                            < cur["misses"] + lam * cur["payload_bytes"] / 1e6 - 1e-12):
                        state, cur, improved = trial, ev, True
            print(f"lambda {lam}: pass {passes} -> search misses {cur['misses']} "
                  f"payload {cur['payload_bytes']:,} B ({time.monotonic() - t0:.1f} s)",
                  flush=True)
            if not improved:
                break
        rep = evaluate(state, REPORT_IDX, "report")
        hist = {str(b): sum(1 for n in names if state[n] == b) for b in WIDTHS}
        policies.append({"lambda_misses_per_MB": lam, "passes": passes,
                         "bits_by_matrix": state, "search_half": cur,
                         "report_half": rep, "histogram": hist})
        print(f"lambda {lam}: REPORT top1 {rep['argmax_matches']}/96 KL {rep['mean_KL_bits']:.6g} "
              f"payload {rep['payload_bytes']:,} B hist {hist['4']}/{hist['5']}/{hist['6']}/{hist['8']}",
              flush=True)

    ex.apply_variant(params, orig, quant, fp32)

    # the question: any policy at or below W5's bytes reaching W5's top-1?
    beats = [{"lambda": p["lambda_misses_per_MB"],
              "payload_bytes": p["report_half"]["payload_bytes"],
              "argmax_matches": p["report_half"]["argmax_matches"],
              "mean_KL_bits": p["report_half"]["mean_KL_bits"]}
             for p in policies
             if p["report_half"]["payload_bytes"] <= w5_bytes
             and p["report_half"]["argmax_matches"] >= w5_top1]

    record = {
        "schema": "t64.pebble25.mixed_allocation.top1/1",
        "bead": "b-v2qma",
        "seat": "tensor64-lead",
        "classification": ("HOST-CPU quality measurement on the pinned 25M checkpoint; "
                           "no N64/RSP/PI/ROM/timing claim"),
        "objective": "misses + lambda * payload_MB, coordinate descent on the search half",
        "lambda_units": "misses per MB",
        "protocol": {"search_half": "panel prompts 0,2,4,6 = 96 positions",
                     "report_half": "panel prompts 1,3,5,7 = 96 positions, never used by the search",
                     "start_bits": START_BITS, "max_passes": MAX_PASSES,
                     "evaluations": len(cache)},
        "uniform": {k: {"report": v["report"], "full": v["full"]} for k, v in uniform.items()},
        "w5_reference": {"payload_bytes": w5_bytes, "argmax_matches": w5_top1},
        "policies": policies,
        "test_no_worse_bytes_and_no_worse_top1": {
            "question": (f"any policy at or below {w5_bytes:,} B with at least "
                         f"{w5_top1}/96 held-out argmax?"),
            "answer": "yes" if beats else "no",
            "witnesses": beats,
        },
        "wall_clock_host_cpu_s": round(time.monotonic() - t0, 3),
        "not_claimed": [
            "that these eight prompts generalise beyond themselves",
            "that top-1 is the accepted criterion (still the open owner question)",
            "global optimality of any allocation - coordinate descent is local",
            "any hardware timing",
        ],
    }
    if out_path:
        out_path.write_text(json.dumps(record, indent=2) + "\n")
        print(f"wrote {out_path}")

    print(f"\n{'lambda':>8s} {'MB':>8s} {'top1':>7s} {'misses':>7s} {'KL':>10s}  hist 4/5/6/8")
    for p in policies:
        r = p["report_half"]
        h = p["histogram"]
        print(f"{p['lambda_misses_per_MB']:8.2f} {r['payload_bytes']/1e6:8.3f} "
              f"{r['argmax_matches']:4d}/96 {r['misses']:7d} {r['mean_KL_bits']:10.6g}  "
              f"{h['4']}/{h['5']}/{h['6']}/{h['8']}")
    print(f"\nwitnesses at <= W5 bytes with >= {w5_top1}/96: {len(beats)} -> "
          f"{record['test_no_worse_bytes_and_no_worse_top1']['answer'].upper()}")
    print(f"wall clock (host CPU): {record['wall_clock_host_cpu_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

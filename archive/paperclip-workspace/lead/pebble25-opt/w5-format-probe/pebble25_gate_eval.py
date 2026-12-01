#!/usr/bin/env python3
"""Pebble-25M: evaluate policies against the OWNER CRITERION, not against argmax count.

Owner decision 2026-11-24 (AskUserQuestion via claude-rc, recorded on b-v2qma):
  pass/fail acceptance = "never changes a confident choice" (margin-gated top-1);
                          W5 passes, W4 fails
  optimisation        = mean KL, driving per-matrix bit allocation
  a mixed policy qualifies if it passes the gate.

This script does NOT invent a margin threshold. For a policy, a gate violation is a
position where FP32's top-1 has margin m = logit[top1]-logit[top2] and the policy's
top-1 differs. At threshold tau the policy fails iff any violation has m >= tau, so

    policy passes at tau  <=>  tau > max{margin of its violations}

i.e. each policy has ONE number (worst-violation margin) that summarises it under the
whole tau family. "W5 passes, W4 fails" is therefore a statement that

    max_viol_margin(W5) < max_viol_margin(W4)

and the strictest threshold consistent with the owner's Round 1 is
tau* = nextafter(max_viol_margin(W5), +inf). Everything is reported at tau*, plus
violation counts on a small explicit tau grid for readability.

Half discipline: mixed policies were chosen on the search half (prompts 0,2,4,6), so
their gate is measured on the report half (1,3,5,7) only. Uniform widths are reported
on both halves so the full-192 figure can be checked against the owner's Round 1.

Host CPU only. No GPU, console, SC64, ROM, N64 or timing claim. s/token is a PI-bound
DELTA on the W5 all-slimmed frontier (0.671911 s), state terms held fixed; arithmetic,
not a measurement.

Usage: python3 pebble25_gate_eval.py [--out JSON]
"""
from __future__ import annotations

import json
import math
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
import pebble25_mixed_alloc_probe as mp                            # noqa: E402
from gptq_group64 import collect_activations, quantize_gptq_group64  # noqa: E402

torch.set_num_threads(4)

PI_BYTES_PER_S = 19_467_979.06802891   # inherited PI prior, same as the W6 ledger
W5_FRONTIER_S = 0.6719111395327999     # W5 all-slimmed frontier, PLAN-25M row
W5_PAYLOAD_B = 16_619_400
TAU_GRID = (0.0, 0.5, 1.0, 2.0, 4.0)


def top_two_margin(row: np.ndarray) -> tuple[float, int]:
    """(logit[top1] - logit[top2], argmax) for one position."""
    order = np.argsort(row)
    lo, hi = int(order[-2]), int(order[-1])
    return float(row[hi] - row[lo]), hi


def analytic_seconds(payload_bytes: int) -> float:
    """PI-bound delta on the W5 frontier: state terms held, weight stream moves."""
    return W5_FRONTIER_S + (payload_bytes - W5_PAYLOAD_B) / PI_BYTES_PER_S


def main() -> int:
    t0 = time.monotonic()
    out_path = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None

    model, tok, cfg = ex.model_load()
    params = ex.matrices(model)
    names = list(params)
    orig = {n: p.detach().float().clone() for n, p in params.items()}
    print(f"model loaded, {len(names)} matrices ({time.monotonic() - t0:.1f} s)", flush=True)

    cal = ex.teacher_cases(model, tok, ex.CALIBRATION)
    observations = collect_activations(model, cal, params)
    quant: dict[tuple[str, int], tuple] = {}
    for name, w in orig.items():
        for bits in mp.WIDTHS:
            deq, stat, _storage = quantize_gptq_group64(
                w, observations[name], bits, damp_pct=0.01, return_storage=True)
            quant[(name, bits)] = (deq, stat)
    print(f"quantized {len(names)} x {len(mp.WIDTHS)} widths ({time.monotonic() - t0:.1f} s)",
          flush=True)

    fp32_policy = {n: 32 for n in names}
    runs = [mp.greedy_decode(model, tok, text, params, orig, quant, 32) for _k, text in mp.PANEL]
    cases = [{"input_tokens": torch.tensor([r["ids"] + r["tokens"]], dtype=torch.long),
              "start_index": len(r["ids"]) - 1} for r in runs]
    ref = mp.aligned_rows(model, cases, params, orig, quant, fp32_policy)
    print(f"8 prompts decoded, FP32 references built ({time.monotonic() - t0:.1f} s)", flush=True)

    # FP32 margins are policy-independent: compute once.
    margins = [[top_two_margin(ref[ci][s])[0] for s in range(mp.N_NEW)]
               for ci in range(len(cases))]
    fp_top = [[top_two_margin(ref[ci][s])[1] for s in range(mp.N_NEW)]
              for ci in range(len(cases))]

    def measure(policy: dict[str, int], idx: list[int]) -> dict:
        rows = mp.aligned_rows(model, [cases[i] for i in idx], params, orig, quant, policy)
        viol_margins: list[float] = []
        kls: list[float] = []
        match = 0
        n = 0
        for ci_local, ci in enumerate(idx):
            for s in range(mp.N_NEW):
                kls.append(mp.kl_bits(ref[ci][s], rows[ci_local][s]))
                same = int(rows[ci_local][s].argmax()) == fp_top[ci][s]
                match += same
                n += 1
                if not same:
                    viol_margins.append(margins[ci][s])
        viol_margins.sort()
        payload = ex.policy_bytes(orig, quant, policy)
        return {
            "positions": n,
            "argmax_matches": match,
            "mean_KL_bits": float(np.mean(kls)),
            "payload_bytes": int(payload),
            "violations": len(viol_margins),
            "worst_violation_margin": (viol_margins[-1] if viol_margins else None),
            "violation_margins": [round(m, 6) for m in viol_margins],
            "passes_at": {str(tau): (not viol_margins or tau > viol_margins[-1])
                          for tau in TAU_GRID},
            "analytic_s_per_token": analytic_seconds(int(payload)),
        }

    report_idx, full_idx = mp.REPORT_IDX, list(range(len(mp.PANEL)))

    uniform: dict[str, dict] = {}
    for label, bits in (("W8", 8), ("W6", 6), ("W5", 5), ("W4", 4)):
        pol = {n: bits for n in names}
        uniform[label] = {"report": measure(pol, report_idx), "full": measure(pol, full_idx)}
        r = uniform[label]["report"]
        print(f"uniform {label}: report {r['argmax_matches']}/{r['positions']} "
              f"worst-viol {r['worst_violation_margin']} KL {r['mean_KL_bits']:.6g} "
              f"| full worst-viol {uniform[label]['full']['worst_violation_margin']}",
              flush=True)

    # The owner's Round 1 says W5 passes and W4 fails. Derive the threshold rather than
    # assume one; report a check so a data change breaks loudly.
    w5 = uniform["W5"]["report"]["worst_violation_margin"]
    w4 = uniform["W4"]["report"]["worst_violation_margin"]
    if w5 is None or w4 is None:
        print("GATE UNDEFINED: a uniform width has no violations; owner premise not testable")
        return 1
    tau_star = math.nextafter(w5, math.inf)
    premise = {"w5_worst_margin": w5, "w4_worst_margin": w4,
               "tau_star": tau_star,
               "interval_exists": w5 < w4,
               "w5_passes_at_tau_star": tau_star > w5,
               "w4_fails_at_tau_star": w4 >= tau_star}
    print(f"owner premise: W5 worst viol {w5:.6g} < W4 worst viol {w4:.6g} "
          f"-> interval {w5 < w4}; tau* = {tau_star:.6g}", flush=True)
    if not premise["interval_exists"]:
        print("WARNING: no tau separates W5-pass from W4-fail on the report half")

    def gate_at_tau(rec: dict, tau: float) -> bool:
        wv = rec["worst_violation_margin"]
        return wv is None or tau > wv

    mixed: list[dict] = []
    for src_path, tag in ((WS / "PEBBLE25_MIXED_ALLOC.json", "kl_alloc"),
                          (WS / "PEBBLE25_ALLOC_TOP1.json", "top1_alloc")):
        doc = json.loads(src_path.read_text())
        seen: set[tuple] = set()
        for p in doc["policies"]:
            bits = p["bits_by_matrix"]
            key = tuple(bits[n] for n in names)
            if key in seen:
                continue
            seen.add(key)
            rec = measure(bits, report_idx)
            mixed.append({
                "source": tag,
                "lambda": p.get("lambda", p.get("lambda_misses_per_MB")),
                "bits_by_matrix": bits,
                "report": rec,
                "gate_at_tau_star": gate_at_tau(rec, tau_star),
                "delta_bytes_pct_vs_w5": 100.0 * (rec["payload_bytes"] / W5_PAYLOAD_B - 1.0),
                "delta_KL_pct_vs_w5": 100.0 * (rec["mean_KL_bits"]
                                               / uniform["W5"]["report"]["mean_KL_bits"] - 1.0),
            })
            print(f"{tag} lambda {p.get('lambda', p.get('lambda_misses_per_MB'))}: "
                  f"gate@tau* {mixed[-1]['gate_at_tau_star']} "
                  f"worst-viol {rec['worst_violation_margin']} "
                  f"KL {rec['mean_KL_bits']:.6g} bytes {rec['payload_bytes']:,}",
                  flush=True)

    qualifiers = [m for m in mixed if m["gate_at_tau_star"]]
    qualifiers.sort(key=lambda m: (m["report"]["mean_KL_bits"], m["report"]["payload_bytes"]))
    best = qualifiers[0] if qualifiers else None

    doc = {
        "schema": "t64.pebble25.gate_eval.v1",
        "bead": "b-v2qma",
        "seat": "tensor64-lead",
        "criterion": {
            "gate": "never changes a confident choice (margin-gated top-1)",
            "owner_round1": "W5 passes, W4 fails",
            "derivation": "policy passes at tau iff tau > max margin among its top-1 flips",
            "tau_star": tau_star,
            "tau_grid": list(TAU_GRID),
        },
        "premise_check": premise,
        "uniform": uniform,
        "mixed": mixed,
        "qualifiers_at_tau_star": len(qualifiers),
        "best_qualifier": best,
        "s_per_token_basis": {
            "formula": "W5_FRONTIER_S + (payload - W5_PAYLOAD_B)/PI_BYTES_PER_S",
            "note": "PI-bound delta on the W5 all-slimmed frontier; state terms held fixed; "
                    "arithmetic, not a measurement",
        },
        "wall_clock_host_cpu_s": round(time.monotonic() - t0, 1),
        "not_claimed": ["any N64, RSP, PI, ROM or hardware timing",
                        "emulator behaviour", "token-id equality as a gate"],
    }
    if out_path:
        out_path.write_text(json.dumps(doc, indent=2) + "\n")
        print(f"wrote {out_path}", flush=True)
    print(f"done in {time.monotonic() - t0:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

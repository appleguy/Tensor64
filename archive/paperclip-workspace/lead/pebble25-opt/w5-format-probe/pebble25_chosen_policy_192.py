#!/usr/bin/env python3
"""Put the owner's CHOSEN policy on the same 192-position panel as the published anchors.

Why this exists
---------------
`PEBBLE25_GATE.json` measured every mixed policy on the report half only (prompts 1,3,5,7),
because the allocation search saw prompts 0,2,4,6 and a held-out estimate must not reuse
them. That is the right discipline for a verdict, but it leaves one line unusable:

    the chosen policy's KL (3.454e-2) is comparable to W5's 4.285e-2 on that half,
    NOT to the published W5 figure of 5.3529e-2, which is a 192-position number.

The owner was asked to accept "W5 + 1.571% bytes, -19.39% KL" as a policy. -19.39% is a
half-panel ratio; the absolute KL that goes next to the published anchors does not exist
in any receipt yet. This script measures it, and labels it for what it is.

What this number is and is NOT
------------------------------
* It IS a like-for-like measurement: same 8 prompts, same 192 aligned positions, same
  metric (`kl_bits`), same quantizer and calibration as RESULT.md / RESULT-GENERATION.md,
  measured in the same run as the four uniform widths that produce the published anchors.
* It is NOT an unbiased held-out estimate. Half of these positions (0,2,4,6) were visible
  to the allocation search that chose the policy. The held-out verdict stays the report-half
  row in PEBBLE25_GATE.json and is carried forward here, not replaced.

Checks that break loudly rather than silently:
* FP32 identity control must be exactly 0.0 KL at 192/192 argmax.
* Each uniform full-panel row must reproduce PEBBLE25_GATE.json's `uniform.*.full` to 1e-12
  relative (same code path, so any drift is a real change, not noise).

Host CPU only. No GPU, console, SC64, ROM, N64, or timing claim. s/token is a PI-bound
DELTA on the W5 all-slimmed frontier (state terms fixed), arithmetic and not a measurement.

Usage: python3 pebble25_chosen_policy_192.py [--out JSON]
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

sys.path.insert(2, str(WS.parent))
import pebble25_mixed_quant as ex                                  # noqa: E402
import pebble25_policy_ledger_price as ledger                      # noqa: E402
import pebble25_mixed_alloc_probe as mp                            # noqa: E402
from gptq_group64 import collect_activations, quantize_gptq_group64  # noqa: E402

torch.set_num_threads(4)

PI_BYTES_PER_S = 19_467_979.06802891
W5_FRONTIER_S = 0.6719111395327999
W5_PAYLOAD_B = 16_619_400
TAU_GRID = (0.0, 0.5, 1.0, 2.0, 4.0)


def derive_tau_star() -> tuple[float, dict]:
    """tau* = nextafter(W5's worst report-half flip margin, +inf), derived in the gate receipt.

    Read the premise from PEBBLE25_GATE.json and re-derive, rather than restating a constant:
    the first draft of this script hardcoded 0.5491704940795898, which is W5's margin itself
    and one ulp BELOW tau*, and that silently turned an equality case (lambda 0.01, whose worst
    full-panel flip is W5's own position) into a fail. Derive, then assert the receipt agrees.
    """
    import math as _math
    gate_path = WS / "PEBBLE25_GATE.json"
    if not gate_path.exists():
        raise SystemExit("PEBBLE25_GATE.json missing: tau* is derived there, not here")
    gate = json.loads(gate_path.read_text())
    w5_margin = gate["premise_check"]["w5_worst_margin"]
    tau = _math.nextafter(w5_margin, _math.inf)
    stored = gate["criterion"]["tau_star"]
    if abs(tau - stored) > 1e-12:
        raise SystemExit(f"tau* disagreement: derived {tau!r} vs receipt {stored!r}")
    return tau, {"w5_worst_report_half_margin": w5_margin, "tau_star": tau,
                 "receipt_field": stored,
                 "rule": "policy passes at tau iff tau > its worst violation margin"}


def top_two_margin(row: np.ndarray) -> tuple[float, int]:
    order = np.argsort(row)
    lo, hi = int(order[-2]), int(order[-1])
    return float(row[hi] - row[lo]), hi


def analytic_seconds(payload_bytes: int) -> float:
    return W5_FRONTIER_S + (payload_bytes - W5_PAYLOAD_B) / PI_BYTES_PER_S


def main() -> int:
    t0 = time.monotonic()
    out_path = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
    tau_star, tau_basis = derive_tau_star()
    print(f"tau* = {tau_star!r} (nextafter of W5 report-half worst flip "
          f"{tau_basis['w5_worst_report_half_margin']!r})", flush=True)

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

    runs = [mp.greedy_decode(model, tok, text, params, orig, quant, 32) for _k, text in mp.PANEL]
    cases = [{"input_tokens": torch.tensor([r["ids"] + r["tokens"]], dtype=torch.long),
              "start_index": len(r["ids"]) - 1} for r in runs]
    ref = mp.aligned_rows(model, cases, params, orig, quant, {n: 32 for n in names})
    print(f"8 prompts decoded, FP32 references built ({time.monotonic() - t0:.1f} s)", flush=True)

    margins = [[top_two_margin(ref[ci][s])[0] for s in range(mp.N_NEW)]
               for ci in range(len(cases))]
    fp_top = [[top_two_margin(ref[ci][s])[1] for s in range(mp.N_NEW)]
              for ci in range(len(cases))]

    def measure(policy: dict[str, int], idx: list[int]) -> dict:
        rows = mp.aligned_rows(model, [cases[i] for i in idx], params, orig, quant, policy)
        viol: list[float] = []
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
                    viol.append(margins[ci][s])
        viol.sort()
        payload = ex.policy_bytes(orig, quant, policy)
        return {
            "positions": n,
            "argmax_matches": match,
            "mean_KL_bits": float(np.mean(kls)),
            "max_KL_bits": float(np.max(kls)),
            "payload_bytes": int(payload),
            "violations": len(viol),
            "worst_violation_margin": (viol[-1] if viol else None),
            "violation_margins": [round(m, 6) for m in viol],
            "passes_at": {str(tau): (not viol or tau > viol[-1]) for tau in TAU_GRID},
            "gate_at_tau_star": (not viol or tau_star > viol[-1]),
            "analytic_s_per_token": analytic_seconds(int(payload)),
        }

    full_idx = list(range(len(mp.PANEL)))
    half = len(mp.PANEL) // 2

    # Identity control first: same policy both sides, must be exactly zero.
    ident = measure({n: 32 for n in names}, full_idx)
    print(f"identity control: KL {ident['mean_KL_bits']:.3g} "
          f"argmax {ident['argmax_matches']}/{ident['positions']}", flush=True)
    if ident["mean_KL_bits"] != 0.0 or ident["argmax_matches"] != ident["positions"]:
        print("FAIL: FP32 identity control is not exact; refusing to report")
        return 1

    uniform: dict[str, dict] = {}
    for label, bits in (("W8", 8), ("W6", 6), ("W5", 5), ("W4", 4)):
        rec = measure({n: bits for n in names}, full_idx)
        uniform[label] = rec
        print(f"uniform {label} full-192: KL {rec['mean_KL_bits']:.6g} "
              f"argmax {rec['argmax_matches']}/192 worst-viol {rec['worst_violation_margin']} "
              f"bytes {rec['payload_bytes']:,} s/tok {rec['analytic_s_per_token']:.6f}",
              flush=True)

    # Reproduce the prior receipt's full-panel rows; a mismatch means the code path changed.
    prior_path = WS / "PEBBLE25_GATE.json"
    repro: dict[str, dict] = {}
    if prior_path.exists():
        prior = json.loads(prior_path.read_text())
        for label in ("W8", "W6", "W5", "W4"):
            try:
                old = prior["uniform"][label]["full"]
            except (KeyError, TypeError):
                repro[label] = {"checked": False, "reason": "no prior full row"}
                continue
            got = uniform[label]
            same_kl = abs(got["mean_KL_bits"] - old["mean_KL_bits"]) <= 1e-12 * max(
                1.0, abs(old["mean_KL_bits"]))
            repro[label] = {
                "checked": True,
                "prior_mean_KL_bits": old["mean_KL_bits"],
                "reproduced_mean_KL_bits": got["mean_KL_bits"],
                "argmax_same": got["argmax_matches"] == old["argmax_matches"],
                "kl_agrees": bool(same_kl),
            }
        bad = [k for k, v in repro.items() if v["checked"] and not (v["kl_agrees"] and v["argmax_same"])]
        print(f"prior-receipt reproduction: {len(repro) - len(bad)}/{len(repro)} agree"
              + (f" MISMATCH {bad}" if bad else ""), flush=True)
        if bad:
            print("FAIL: full-panel uniform rows no longer reproduce PEBBLE25_GATE.json")
            return 1

    # The chosen policy plus the alternative the owner may prefer at +10.5% bytes.
    chosen: list[dict] = []
    alloc = json.loads((WS / "PEBBLE25_MIXED_ALLOC.json").read_text())
    wanted = {0.03: "chosen (recommended)", 0.01: "alternate (+10.5% bytes)"}
    seen: set[tuple] = set()
    for p in alloc["policies"]:
        lam = p.get("lambda")
        if lam not in wanted:
            continue
        bits = p["bits_by_matrix"]
        key = tuple(bits[n] for n in names)
        if key in seen:
            continue
        seen.add(key)
        rec = measure(bits, full_idx)
        # Exact ledger price: payload-byte extrapolation is what `rec` stores, and it is an
        # approximation because a per-matrix bit change re-solves the RDRAM pin knapsack.
        entries = [ledger.rl.matrix_record(n, tuple(w.shape), bits[n]) for n, w in orig.items()]
        lp = ledger.price(entries)
        w5_entries = [ledger.rl.matrix_record(n, tuple(w.shape), 5) for n, w in orig.items()]
        w5_lp = ledger.price(w5_entries)
        if lp["payload_B"] != rec["payload_bytes"]:
            print(f"FAIL: ledger payload {lp['payload_B']:,} != measured {rec['payload_bytes']:,}")
            return 1
        chosen.append({
            "source": "kl_alloc",
            "lambda": lam,
            "role": wanted[lam],
            "bits_by_matrix": bits,
            "full_192": rec,
            "ledger_pi_B": lp["pi_B"],
            "ledger_s_per_token": lp["seconds"],
            "linear_s_per_token": rec["analytic_s_per_token"],
            "linear_error_ms": 1000.0 * (rec["analytic_s_per_token"] - lp["seconds"]),
            "pin_changed_vs_uniform_w5": lp["pinned"] != w5_lp["pinned"],
            "pin_set": lp["pinned"],
            "delta_bytes_pct_vs_w5_full": 100.0 * (rec["payload_bytes"] / W5_PAYLOAD_B - 1.0),
            "delta_KL_pct_vs_w5_full": 100.0 * (rec["mean_KL_bits"]
                                                / uniform["W5"]["mean_KL_bits"] - 1.0),
        })
        print(f"mixed lambda {lam} ({wanted[lam]}) full-192: KL {rec['mean_KL_bits']:.6g} "
              f"argmax {rec['argmax_matches']}/192 worst-viol {rec['worst_violation_margin']} "
              f"bytes {rec['payload_bytes']:,} s/tok {rec['analytic_s_per_token']:.6f} "
              f"gate@tau* {rec['gate_at_tau_star']}", flush=True)

    wall = round(time.monotonic() - t0, 1)
    doc = {
        "schema": "t64.pebble25.chosen_policy_192.v1",
        "bead": "b-v2qma",
        "seat": "tensor64-lead",
        "purpose": ("chosen-policy KL on the same 192-position panel as the published anchors; "
                    "comparability figure, NOT an unbiased held-out estimate"),
        "held_out_discipline": {
            "policies_selected_on": [0, 2, 4, 6],
            "held_out_report_half": [1, 3, 5, 7],
            "note": ("half of these 192 positions were visible to the allocation search; the "
                     "held-out verdict remains PEBBLE25_GATE.json mixed[].report"),
            "half_size": half,
        },
        "tau_star": tau_star,
        "tau_basis": tau_basis,
        "tau_source": ("derived in PEBBLE25_GATE.json from W5's worst report-half flip; "
                       "re-derived here from that receipt's premise, not restated"),
        "identity_control": ident,
        "uniform_full_192": uniform,
        "prior_receipt_reproduction": repro,
        "chosen_policies_full_192": chosen,
        "s_per_token_basis": ("full_192.analytic_s_per_token is a LINEAR payload-byte "
                              "extrapolation from the W5 all-slimmed frontier and is retained "
                              "only for continuity; ledger_s_per_token is the exact price from "
                              "the roofline's own pi_B = code - pinned_saved + kv + conv + "
                              "embed_row, with the pin knapsack re-solved per policy. Use the "
                              "ledger value. See PEBBLE25_POLICY_LEDGER_PRICE.json."),
        "wall_clock_host_cpu_s": wall,
        "not_claimed": ["no GPU, console, SC64, ROM, N64 or hardware timing",
                        "s/token is analytic, not measured",
                        "full-192 KL of a searched policy is a comparability figure, not held-out"],
    }
    if out_path:
        out_path.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote {out_path} ({wall} s)", flush=True)
    else:
        print(json.dumps(doc, indent=1)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

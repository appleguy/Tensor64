#!/usr/bin/env python3
"""Verifier for PEBBLE25_CHOSEN_POLICY_192.json.

Recomputes every derived number in the receipt from the measured fields and asserts the
claims that will be written into the RESULT. Runs five negative controls that each must
fail the intended named check, so a green run means the checks are live rather than vacuous.

Checks
------
A. identity control is exactly 0.0 KL and 192/192 argmax.
B. each uniform full-192 row reproduces PEBBLE25_GATE.json uniform.<W>.full (the prior
   receipt this run is supposed to be comparable with).
C. delta_bytes_pct / delta_KL_pct recompute from payload_bytes and mean_KL_bits.
D. dominance claims:
     D1 chosen KL < uniform W5 KL on the full panel
     D2 chosen worst_violation_margin <= uniform W5 worst_violation_margin (gate margin
        is not worse than the policy it must beat)
     D3 chosen payload_bytes > W5 payload_bytes (< +2% as reported)
E. tau_star in the receipt equals the derived value in PEBBLE25_GATE.json.

Usage: python3 check_chosen_policy_192.py [--file JSON] [--expect PASS]
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

WS = Path(__file__).resolve().parent
W5_PAYLOAD_B = 16_619_400

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, bool(ok), detail))
    return bool(ok)


def close(a: float, b: float, rel: float = 1e-9, absolute: float = 0.0) -> bool:
    return abs(a - b) <= max(absolute, rel * max(abs(a), abs(b)))


def run_checks(doc: dict, gate: dict) -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []

    def ck(name: str, ok: bool, detail: str = "") -> None:
        out.append((name, bool(ok), detail))

    ident = doc["identity_control"]
    ck("A.identity_KL_exact_zero", ident["mean_KL_bits"] == 0.0, f"KL={ident['mean_KL_bits']}")
    ck("A.identity_argmax_all", ident["argmax_matches"] == ident["positions"],
       f"{ident['argmax_matches']}/{ident['positions']}")

    uniform = doc["uniform_full_192"]
    for label in ("W8", "W6", "W5", "W4"):
        old = gate["uniform"][label]["full"]
        new = uniform[label]
        ck(f"B.{label}_reproduces_prior_KL", close(new["mean_KL_bits"], old["mean_KL_bits"]),
           f"new={new['mean_KL_bits']:.9g} prior={old['mean_KL_bits']:.9g}")
        ck(f"B.{label}_reproduces_prior_argmax", new["argmax_matches"] == old["argmax_matches"],
           f"new={new['argmax_matches']} prior={old['argmax_matches']}")
        ck(f"B.{label}_reproduces_prior_worst_margin",
           (new["worst_violation_margin"] is None and old["worst_violation_margin"] is None)
           or close(new["worst_violation_margin"], old["worst_violation_margin"], rel=0.0,
                    absolute=1e-15),
           f"new={new['worst_violation_margin']} prior={old['worst_violation_margin']}")

    w5 = uniform["W5"]
    for pol in doc["chosen_policies_full_192"]:
        lam = pol["lambda"]
        rec = pol["full_192"]
        db = 100.0 * (rec["payload_bytes"] / W5_PAYLOAD_B - 1.0)
        dk = 100.0 * (rec["mean_KL_bits"] / w5["mean_KL_bits"] - 1.0)
        ck(f"C.lambda_{lam}_delta_bytes", close(pol["delta_bytes_pct_vs_w5_full"], db, 1e-9),
           f"claimed={pol['delta_bytes_pct_vs_w5_full']:.6f} recomputed={db:.6f}")
        ck(f"C.lambda_{lam}_delta_KL", close(pol["delta_KL_pct_vs_w5_full"], dk, 1e-9),
           f"claimed={pol['delta_KL_pct_vs_w5_full']:.6f} recomputed={dk:.6f}")

    chosen = next(p for p in doc["chosen_policies_full_192"] if p["lambda"] == 0.03)
    rec = chosen["full_192"]
    ck("D1.chosen_KL_below_W5", rec["mean_KL_bits"] < w5["mean_KL_bits"],
       f"{rec['mean_KL_bits']:.6g} vs {w5['mean_KL_bits']:.6g}")
    ck("D2.chosen_gate_margin_not_worse", rec["worst_violation_margin"] <= w5["worst_violation_margin"],
       f"{rec['worst_violation_margin']} vs {w5['worst_violation_margin']}")
    ck("D3.chosen_bytes_within_2pct_of_W5",
       W5_PAYLOAD_B < rec["payload_bytes"] <= W5_PAYLOAD_B * 1.02,
       f"{rec['payload_bytes']:,} B")

    # The prior receipt serialised criterion.tau_star rounded to 14 decimals, so compare the
    # exact derivation (nextafter of W5's worst report-half margin) rather than the rounded
    # field, then confirm the rounded field agrees to its own precision.
    exact_tau = math.nextafter(gate["premise_check"]["w5_worst_margin"], math.inf)
    ck("E.tau_star_is_exact_nextafter_of_w5_margin", doc["tau_star"] == exact_tau,
       f"{doc['tau_star']!r} vs nextafter({gate['premise_check']['w5_worst_margin']!r})={exact_tau!r}")
    ck("E.tau_star_matches_prior_rounded_field",
       close(doc["tau_star"], gate["criterion"]["tau_star"], rel=0.0, absolute=1e-12),
       f"{doc['tau_star']} vs prior field {gate['criterion']['tau_star']} (rounded to 14 dp)")

    ck("F.chosen_fails_tau_star_on_full_panel",
       rec["gate_at_tau_star"] is False,
       "expected: full panel contains a search-half flip above tau*, same as uniform W5")
    return out


def main() -> int:
    argv = sys.argv
    path = Path(argv[argv.index("--file") + 1]) if "--file" in argv else WS / "PEBBLE25_CHOSEN_POLICY_192.json"
    expect = argv[argv.index("--expect") + 1] if "--expect" in argv else "PASS"
    doc = json.loads(path.read_text())
    gate = json.loads((WS / "PEBBLE25_GATE.json").read_text())

    checks = run_checks(doc, gate)

    # Negative controls: each mutation must break a named check.
    controls: list[tuple[str, dict, str]] = []

    d = copy.deepcopy(doc)
    d["chosen_policies_full_192"][0]["full_192"]["mean_KL_bits"] = 9.9e-2
    controls.append(("flipped KL on lambda 0.01", d, "C.lambda_0.01_delta_KL"))

    d = copy.deepcopy(doc)
    for pol in d["chosen_policies_full_192"]:
        if pol["lambda"] == 0.03:
            pol["full_192"]["worst_violation_margin"] = 9.0
    controls.append(("forged gate margin above W5", d, "D2.chosen_gate_margin_not_worse"))

    d = copy.deepcopy(doc)
    for pol in d["chosen_policies_full_192"]:
        if pol["lambda"] == 0.03:
            pol["full_192"]["payload_bytes"] = 12_000_000
    controls.append(("shrunk payload below W5", d, "D3.chosen_bytes_within_2pct_of_W5"))

    d = copy.deepcopy(doc)
    d["uniform_full_192"]["W6"]["mean_KL_bits"] *= 1.01
    controls.append(("tampered W6 full row", d, "B.W6_reproduces_prior_KL"))

    d = copy.deepcopy(doc)
    d["identity_control"]["mean_KL_bits"] = 1e-12
    controls.append(("non-zero identity KL", d, "A.identity_KL_exact_zero"))

    control_out: list[tuple[str, bool, str]] = []
    for label, mutated, target in controls:
        res = run_checks(mutated, gate)
        failed = {n for n, ok, _ in res if not ok}
        control_out.append((label, target in failed, f"target={target} failed={sorted(failed)}"))

    print("checks:")
    for name, ok, detail in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")
    print("negative controls:")
    for label, ok, detail in control_out:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}  {detail}")

    n_pass = sum(1 for _n, ok, _d in checks if ok)
    n_ctl = sum(1 for _l, ok, _d in control_out if ok)
    verdict = "PASS" if (n_pass == len(checks) and n_ctl == len(control_out)) else "FAIL"
    print(f"\nverdict: {verdict}  checks {n_pass}/{len(checks)}  controls {n_ctl}/{len(control_out)}")
    if expect == "PASS":
        return 0 if verdict == "PASS" else 1
    return 0 if verdict == "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())

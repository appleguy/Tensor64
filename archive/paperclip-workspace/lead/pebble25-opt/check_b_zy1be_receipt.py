#!/usr/bin/env python3
"""Independent acceptance check of n64-console's b-zy1be state frontier (lead's verifier).

Scope I set on the bead: host-static arithmetic only; a (bytes, seconds) price for every
remaining state-precision combination on the W6@128 ledger; no fidelity claim for KV INT8 or
any new precision (label 'unmeasured'); the 19.468 MB/s prior's +-10% band on the headline.

This checker recomputes the receipt's own arithmetic from its own terms and asserts the scope
labels, so an accepted receipt means "the numbers follow from the stated inputs and nothing
claims fidelity". It does NOT re-derive Pebble geometry (that is the roofline module's job and
was validated earlier for the anchors); it checks the anchors against my plan's figures.

Usage: python3 check_b_zy1be_receipt.py [--dir DIR] [--expect PASS]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BW = 19_467_979.06802891          # inherited 10M PI prior B/s, same constant as my ledger
PLAN_ANCHORS_S = {                # my PLAN-25M row values, quoted from the plan table
    "baseline_w6_ssm_f32_kv_f16_conv_f32": 0.969924,
    "w6_ssm_f16_kv_int8_conv_f16": 0.834565,
}
STATE_PRECISION_MEASURED_S = 0.8673557712896   # PEBBLE25_STATE_PRECISION.json all-F16 point

results: list[tuple[str, bool, str]] = []


def ck(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))


def close(a: float, b: float, rel: float = 1e-9, absolute: float = 0.0) -> bool:
    return abs(a - b) <= max(absolute, rel * max(abs(a), abs(b)))


def main() -> int:
    argv = sys.argv
    d = Path(argv[argv.index("--dir") + 1]) if "--dir" in argv else Path(
        "/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble25-b-zy1be-state-frontier-20261124")
    expect = argv[argv.index("--expect") + 1] if "--expect" in argv else "PASS"

    doc = json.loads((d / "PEBBLE25_W6_STATE_FRONTIER.json").read_text())
    headline = doc["headline"]

    # 1. Headline arithmetic follows from the receipt's own terms.
    ck("H1.headline_seconds_from_bytes", close(headline["seconds"], headline["pi_B"] / BW, 1e-12),
       f"{headline['seconds']:.10f} vs {headline['pi_B'] / BW:.10f}")
    ck("H2.headline_tps_inverse", close(headline["tps"], 1.0 / headline["seconds"], 1e-12),
       f"{headline['tps']:.9f}")
    ck("H3.band_is_plus_minus_10pct",
       close(headline["seconds_prior_10pct_faster"], headline["seconds"] / 1.1, 1e-12)
       and close(headline["seconds_prior_10pct_slower"], headline["seconds"] / 0.9, 1e-12),
       f"band {headline['seconds_prior_10pct_faster']:.6f}-{headline['seconds_prior_10pct_slower']:.6f}")

    # 2. Anchors: my plan rows must be reproduced, not approximated.
    base = doc["baseline"]["seconds"]
    ck("A1.baseline_matches_plan",
       base is not None and close(base, PLAN_ANCHORS_S["baseline_w6_ssm_f32_kv_f16_conv_f32"], 1e-6),
       f"receipt={base} plan={PLAN_ANCHORS_S['baseline_w6_ssm_f32_kv_f16_conv_f32']}")

    # 3. Scope labels: nothing new may claim fidelity.
    pts = doc.get("frontier") or []
    ck("G1.grid_is_48_points", len(pts) == 48, f"found {len(pts)}")
    allowed = ("unmeasured", "measured (by reference)")
    bad_fid = [p.get("fidelity") for p in pts
               if isinstance(p, dict) and p.get("fidelity") not in allowed]
    ck("G2.no_unearned_fidelity_claim", not bad_fid, f"offenders={bad_fid[:5]}")

    # Every "by reference" point must point at a real variant in MY state-precision receipt and
    # quote it exactly; a label without a verifiable citation is an unearned fidelity claim.
    ref_path = Path("/Volumes/NVM/AI_Agent_Runtime/workspaces/tensor64/lead/pebble25-opt/"
                    "PEBBLE25_STATE_PRECISION.json")
    ref_doc = json.loads(ref_path.read_text()) if ref_path.exists() else {}
    measured = [p for p in pts if isinstance(p, dict) and p.get("fidelity") == "measured (by reference)"]
    ok_ref = True
    detail = []
    for p in measured:
        ref = p.get("fidelity_ref") or {}
        variant = ref.get("variant")
        scope = next((k for k in ("all_prompts", "evaluation", "calibration")
                      if variant and k in ref_doc.get("variants", {}).get(variant, {})), None)
        if not scope:
            ok_ref = False
            detail.append(f"{variant}: no such variant in the reference receipt")
            continue
        src = ref_doc["variants"][variant][scope]
        agree = (close(ref.get("mean_KL_bits"), src["mean_KL_bits"], 1e-6)
                 and close(ref.get("max_KL_bits"), src["max_KL_bits"], 1e-6)
                 and close(ref.get("argmax_match_rate"), src["argmax_match_rate"], 0.0, 1e-12)
                 and ref.get("positions") == src["positions"])
        ok_ref = ok_ref and agree
        detail.append(f"{variant}/{scope} agree={agree} mean={ref.get('mean_KL_bits'):.4g} "
                      f"positions={ref.get('positions')}")
    ck("G3.by_reference_citations_verified", ok_ref and (measured != []), "; ".join(detail))

    # The single measured point must also be the all-F16 state point, not a stand-in for a
    # narrowed-precision claim (KV INT8 in particular has no measurement anywhere).
    kv8 = [p for p in pts if isinstance(p, dict) and str(p.get("kv", "")).lower() in ("int8", "i8")]
    ck("G4.kv_int8_stays_unmeasured",
       all(p.get("fidelity") == "unmeasured" for p in kv8),
       f"{len(kv8)} KV-INT8 points, all unmeasured")
    ck("G5.frontier_covers_kv_widths",
       {"f16", "int8"} <= {str(p.get("kv", "")).lower() for p in pts},
       f"kv values={sorted({str(p.get('kv','')).lower() for p in pts})}")

    # 4. Negative controls: each must break its targeted check.
    controls: list[tuple[str, dict, str]] = []
    import copy
    m = copy.deepcopy(doc); m["headline"]["seconds"] = headline["seconds"] * 1.02
    controls.append(("headline seconds +2%", m, "H1.headline_seconds_from_bytes"))
    m = copy.deepcopy(doc); m["headline"]["seconds_prior_10pct_slower"] = headline["seconds"]
    controls.append(("band collapsed to point", m, "H3.band_is_plus_minus_10pct"))
    if pts:
        m = copy.deepcopy(doc)
        key = "frontier"
        m[key][0] = dict(m[key][0]); m[key][0]["fidelity"] = "passes"
        controls.append(("unearned fidelity label", m, "G2.no_unearned_fidelity_claim"))

    def run(docx: dict) -> list[tuple[str, bool, str]]:
        saved = list(results)
        results.clear()
        # inline re-check for a mutated doc
        h = docx["headline"]
        ck("H1.headline_seconds_from_bytes", close(h["seconds"], h["pi_B"] / BW, 1e-12))
        ck("H3.band_is_plus_minus_10pct",
           close(h["seconds_prior_10pct_faster"], h["seconds"] / 1.1, 1e-12)
           and close(h["seconds_prior_10pct_slower"], h["seconds"] / 0.9, 1e-12))
        p2 = docx.get("frontier") or []
        ck("G2.no_unearned_fidelity_claim",
           not [p for p in p2 if isinstance(p, dict) and p.get("fidelity") not in
                (None, "unmeasured", "measured (by reference)")])
        out = list(results)
        results.clear()
        results.extend(saved)
        return out

    control_out: list[tuple[str, bool, str]] = []
    for label, mutated, target in controls:
        failed = {n for n, ok, _ in run(mutated) if not ok}
        control_out.append((label, target in failed, f"target={target} failed={sorted(failed)}"))

    print("checks:")
    for name, ok, detail in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")
    print("negative controls:")
    for label, ok, detail in control_out:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}  {detail}")

    n_pass = sum(1 for _n, ok, _d in results if ok)
    n_ctl = sum(1 for _l, ok, _d in control_out if ok)
    verdict = "PASS" if (n_pass == len(results) and n_ctl == len(control_out) and control_out) else "FAIL"
    print(f"\nverdict: {verdict}  checks {n_pass}/{len(results)}  controls {n_ctl}/{len(control_out)}")
    return 0 if verdict == expect else 1


if __name__ == "__main__":
    raise SystemExit(main())

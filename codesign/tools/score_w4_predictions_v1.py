#!/usr/bin/env python3
"""Score the frozen W4 reviewer predictions against measured evidence (t64-codesign, 2026-10-20).

Inputs: docs/research_notes/2026-10-19_w4_reviewer_predictions_v1.json (reviewer HYPOTHESES, frozen before
the runs) and docs/research_notes/2026-10-20_w4_measured_evidence_v1.json (MEASURED-PHYS / MEASURED-GPU, with
ANALYTIC values derived only from those). Prints one verdict line per reviewer per item.

Rules (fixed before the first run of this script):
  R1 interval: a [point, lo, hi] forecast HITS iff lo <= measured <= hi; the point error is printed.
  R2 point only (no interval): HIT iff |measured - point| / measured <= 10% (the W2 held-out gate).
  R3 Q4 per-row-scale INT4 and INT2 (absolute rates PENDING, no null-RSPQ baseline): graded by direction.
     Per-row: measured gain vs grouped INT4 is <= +0.1% on both shapes, so a point HITS iff it implies a gain
     <= +5% over 120.7 MMAC/s, and an interval HITS iff lo <= 120.7 * 1.05.
     INT2: measured slower than INT4 on both shapes, so a point HITS iff point <= 120.7 * 1.05 (no speedup
     claimed), and an interval HITS iff lo <= 120.7 (admits INT2 at or below INT4).
  R4 Q4 batch-4: interval HITS iff it contains the ANALYTIC range [148.0, 151.1]; graded PROVISIONAL.
  R5 Q7 ms/token: R1 on the absolute measured value; the predicted increment over the brief's table-on-SD
     base (455.1, SIM) is printed against the measured increment over the same-session control.
  R6 CPU+RSP overlap: a saving range HITS iff it contains the measured P6 saving; an upper bound is
     reported as BOUND-OK / BOUND-VIOLATED, not as a forecast hit.
  R7 Q2 C5: R1 on delta NLL and on the delta MC600 point (L258 vs L255 at 2.8B).
Anything without a measurement prints PENDING.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PRED = REPO / "docs/research_notes/2026-10-19_w4_reviewer_predictions_v1.json"
EVID = REPO / "docs/research_notes/2026-10-20_w4_measured_evidence_v1.json"
REVIEWERS = ("fable", "sol", "glm_full", "glm_flash")


def interval(fc, measured):
    point, lo, hi = fc
    verdict = "HIT" if lo is not None and hi is not None and lo <= measured <= hi else "MISS"
    if lo is None or hi is None:
        verdict = "HIT" if abs(measured - point) / abs(measured) <= 0.10 else "MISS"
        return verdict, f"point {point} vs {measured:.3f} (r {100 * (measured - point) / measured:+.1f}%, R2)"
    return verdict, f"{point} [{lo}, {hi}] vs {measured:.3f} (point err {point - measured:+.3f})"


def per_row(fc, base):
    point, lo, _ = fc
    p = "HIT" if point / base - 1 <= 0.05 else "MISS"
    i = "HIT" if lo <= base * 1.05 else "MISS"
    return p, i, f"implies {100 * (point / base - 1):+.1f}% vs measured <= +0.1%"


def int2(fc, base):
    point, lo, _ = fc
    p = "HIT" if point <= base * 1.05 else "MISS"
    i = "HIT" if lo <= base else "MISS"
    return p, i, f"implies {100 * (point / base - 1):+.1f}% vs measured INT2 slower than INT4"


def score(pred, ev):
    out = []
    k4 = ev["q4_rsp_kernels"]
    base = k4["baseline_int4_grouped_mmacs"]
    t = k4["resident_window_ticks"]
    assert all(t["int4_per_row_symmetric"][s] >= t["int4_grouped"][s] - 1 for s in t["int4_grouped"]), "per-row gain seen"
    assert all(t["int2_signed"][s] > t["int4_grouped"][s] for s in t["int4_grouped"]), "INT2 not slower"
    b4 = k4["batch4_sustained_mmacs_analytic"]
    b4lo, b4hi = sorted((b4["from_120.7"], b4["from_129.4"]))
    q4 = pred["q4_rsp_sustained_mmacs"]
    for r in REVIEWERS:
        p, i, why = per_row(q4[r]["int4_per_row_symmetric"], base)
        out.append(("Q4 per-row INT4 (direction)", r, f"point {p} / interval {i}", why))
        p, i, why = int2(q4[r]["int2"], base)
        out.append(("Q4 INT2 (direction)", r, f"point {p} / interval {i}", why))
        pt, lo, hi = q4[r]["batch4_gemm_all_cols"]
        v = "HIT" if lo <= b4lo and b4hi <= hi else "MISS"
        out.append(("Q4 batch-4 (PROVISIONAL)", r, v, f"{pt} [{lo}, {hi}] vs ANALYTIC [{b4lo}, {b4hi}]"))

    m = ev["q7_physical_ms_per_token"]
    sd_base = m["brief_base_table_on_sd_sim"]
    meas = {
        "C2a_slot_reuse_plus_SD": (m["moe8_slot_reuse_sd8"], m["moe_ctrl"]),
        "C2b_slot_reuse_plus_SD": (m["moe32_slot_reuse_sd8_analytic"]["value"], m["moe_ctrl"]),
        "C3_pingpong_plus_SD": (m["pingpong_sd8"], m["pingpong_ctrl"]),
    }
    q7 = pred["q7_physical_ms_per_token"]
    for r in REVIEWERS:
        for key, (val, ctrl) in meas.items():
            if key not in q7[r]:
                continue
            fc = q7[r][key]
            v, why = interval(fc, val)
            tag = " (ANALYTIC measured value)" if key.startswith("C2b") else ""
            why += f"; increment pred {fc[0] - sd_base:+.1f} vs meas {val - ctrl:+.1f}{tag}"
            out.append((f"Q7 {key}", r, v, why))
        if "C3_exposed_pi_wait_ms" in q7[r]:
            v, why = interval([q7[r]["C3_exposed_pi_wait_ms"], None, None], m["pingpong_exposed_pi_wait_ms"]["value"])
            out.append(("Q7 C3 exposed PI wait ms", r, v, why))

    o = ev["q1_cpu_rsp_overlap"]
    saving = o["p6_saving_ms"]
    q1 = pred["q1_cpu_rsp_overlap_ms_saved"]
    for r in REVIEWERS:
        c = q1[r]
        if "range" in c:
            lo, hi = c["range"]
            out.append(("Q1 CPU+RSP overlap saving", r, "HIT" if lo <= saving <= hi else "MISS",
                        f"[{lo}, {hi}] ms vs measured {saving:.1f}"))
        elif "upper_bound" in c:
            out.append(("Q1 CPU+RSP overlap saving", r, "BOUND-OK" if saving <= c["upper_bound"] else "BOUND-VIOLATED",
                        f"'up to {c['upper_bound']}' vs measured {saving:.1f} ({100 * saving / c['upper_bound']:.0f}% of bound)"))
        elif "ceiling_ratio" in c:
            ratio = o["ctrl"] / o["p6_head_and_ffn_overlap"]
            out.append(("Q1 CPU+RSP overlap saving", r, "BOUND-OK" if ratio <= c["ceiling_ratio"] else "BOUND-VIOLATED",
                        f"ceiling {c['ceiling_ratio']}x vs measured {ratio:.3f}x; row-share probe P3 {o['p3_cpu_gemv_row_share_delta_ms']:+.1f} ms"))
        rng = q7[r].get("cpu_rsp_concurrency_sol5_total_range")
        if rng:
            lo, hi = rng
            pred_save = (q7[r]["concurrency_baseline"] - hi, q7[r]["concurrency_baseline"] - lo)
            v = "HIT" if pred_save[0] <= saving <= pred_save[1] else "MISS"
            out.append(("Q7 CPU+RSP concurrency total", r, v,
                        f"{lo}-{hi} ms from {q7[r]['concurrency_baseline']} (saving {pred_save[0]:.1f}-{pred_save[1]:.1f}) "
                        f"vs measured {o['p6_head_and_ffn_overlap']:.1f} from {o['ctrl']:.1f} (saving {saving:.1f})"))

    c5 = ev["q2_c5_l258_2p8B"]
    q2 = pred["q2_vs_L255_at_2p8B_tokens"]
    for r in REVIEWERS:
        fc = q2[r]["C5"]
        v, why = interval(fc["nll"], c5["delta_nll"])
        out.append(("Q2 C5 dNLL @2.8B", r, v, why))
        v, why = interval(fc["mc"], c5["delta_mc600_chat_acc_norm"][0])
        out.append(("Q2 C5 dMC600 @2.8B", r, v, why))
        others = sorted(k for k in q2[r] if k.startswith("C") and k != "C5")
        out.append(("Q2 other candidates @2.8B", r, "PENDING", ", ".join(others) + ": no matched 2.8B run"))
    for r in REVIEWERS:
        out.append(("Q5c P(MoE beats dense @2.8B)", r, "PENDING", json.dumps(pred["q5c_moe_top1_shared_beats_equal_active_mac_dense_at_2p8B"][r])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", type=Path, default=PRED)
    ap.add_argument("--evidence", type=Path, default=EVID)
    a = ap.parse_args()
    rows = score(json.loads(a.predictions.read_text()), json.loads(a.evidence.read_text()))
    tally = {r: {"HIT": 0, "MISS": 0} for r in REVIEWERS}
    for item, r, v, why in rows:
        print(f"{item:30s} {r:9s} {v:22s} {why}")
        for word in v.replace("/", " ").split():
            if word in ("HIT", "MISS") and "PROVISIONAL" not in item:
                tally[r][word] += 1
    print("\nscored hits / misses (PROVISIONAL and PENDING excluded):")
    for r in REVIEWERS:
        h, mi = tally[r]["HIT"], tally[r]["MISS"]
        print(f"  {r:9s} {h} / {mi}  ({100 * h / max(1, h + mi):.0f}% hit)")


if __name__ == "__main__":
    main()

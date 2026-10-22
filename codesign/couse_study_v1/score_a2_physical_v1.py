#!/usr/bin/env python3
"""Score A2 CDB3-MoE strict console sessions against the frozen SIM (A2 spec 8dffd75; frozen_probes.json 4cfe72b). No refit.

One timing metric: trace wall = mean of TOKEN_BEG periods 1-2 (score_sol10_v3_predictions_v1.session_metrics; the metric
of the frozen bands and of the CDB3 base). SRAM ms/token is reported separately and never compared with the bands.
Usage: score_a2_physical_v1.py --session P1:r1:<capture> ... [--out FILE]   (variants P1, P2, D)
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import score_sol10_v3_predictions_v1 as S  # noqa: E402

STRETCH = 8_357_228
ROMS = {"P1": "db77a20337af023856d9f85a159f4068a12e9f398a170c3eac9aa64044ef1b2a",
        "P2": "346d77602a3bb3e7e900588b4ca89373d62d206b0f32d2f2a49943e63d090218",
        "D": "fab2144e8a5d5e0dd15a8622c2c98569ec21674601e27f5a3077aca7c10faf4c"}
# SIM, frozen 8dffd75 (A2 spec table; hold rows equal frozen_probes.json 4cfe72b)
FROZEN = {("P1", "p5_steady"): (935.94, [934.97, 938.94]), ("P1", "p5_sd8_hold_steady"): (956.52, [955.32, 958.52]),
          ("P2", "p5_steady"): (939.51, [936.70, 945.08]), ("P2", "p5_sd8_hold_steady"): (958.90, [957.02, 962.61])}
# SIM paired deltas on the hold case (frozen_probes sim_delta_vs_dense; P2-P1 = difference of the frozen points)
DELTAS = {("P1", "D"): 2.56, ("P2", "D"): 4.94, ("P2", "P1"): 958.898 - 956.516}
CASES = ("p5_steady", "p5_sd8_hold_steady", "p5_sd8_sched_steady")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", action="append", required=True, help="VARIANT:ROUND:CAPTURE_DIR")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    sessions = []
    for spec in a.session:
        var, rnd, cap = spec.split(":", 2)
        m = S.session_metrics(Path(cap))  # exits unless strict.json passed
        if m["rom_sha256"] != ROMS[var]:
            raise SystemExit(f"{cap}: ROM {m['rom_sha256'][:12]} is not {var}")
        strict = json.loads((Path(cap) / "strict.json").read_text())
        row = {"variant": var, "round": rnd, "capture": cap, "cases": {}}
        for c in CASES:
            mc = m["cases"][c]
            row["cases"][c] = {"trace_wall_ms": mc["wall_ms"], "sram_ms_per_token": strict["cases"][c]["ms_per_decoded_token"],
                               "rdram_highwater_bytes": mc["rdram_highwater_bytes"],
                               "rdram_under_stretch": mc["rdram_highwater_bytes"] <= STRETCH,
                               **{k: mc[k] for k in ("sd_job_ms", "job_reasons", "deadline_hits", "sd_pi_overlaps") if k in mc}}
        sessions.append(row)
    out = {"schema": "t64_a2_physical_score_v1", "metric": "trace wall = mean TOKEN_BEG periods 1-2 (MEASURED-PHYS)",
           "frozen_source": "8dffd75 A2 spec table; codesign/couse_study_v1/frozen_probes.json (4cfe72b)",
           "sessions": sessions, "absolute": {}, "paired": {}, "per_variant": {}}
    for var in ("P1", "P2", "D"):
        rows = [s for s in sessions if s["variant"] == var]
        if not rows:
            continue
        pv = {}
        for c in CASES:
            walls = [r["cases"][c]["trace_wall_ms"] for r in rows]
            pv[c] = {"n": len(walls), "trace_wall_median": statistics.median(walls), "range": max(walls) - min(walls),
                     "sram_median": statistics.median(r["cases"][c]["sram_ms_per_token"] for r in rows),
                     "rdram_highwater_max": max(r["cases"][c]["rdram_highwater_bytes"] for r in rows)}
        pv["sched_minus_hold_per_session"] = [r["cases"]["p5_sd8_sched_steady"]["trace_wall_ms"]
                                              - r["cases"]["p5_sd8_hold_steady"]["trace_wall_ms"] for r in rows]
        out["per_variant"][var] = pv
        for c in ("p5_steady", "p5_sd8_hold_steady"):
            if (var, c) in FROZEN:
                point, band = FROZEN[(var, c)]
                med = pv[c]["trace_wall_median"]
                out["absolute"][f"{var}.{c}"] = {"measured_median": med, "sim_point": point, "sim_band": band,
                                                 "residual": med - point, "verdict": "HIT" if band[0] <= med <= band[1] else "MISS",
                                                 "per_session_hits": sum(band[0] <= r["cases"][c]["trace_wall_ms"] <= band[1] for r in rows)}
    rounds = sorted({s["round"] for s in sessions})
    for (x, y), sim in DELTAS.items():
        ds = []
        for rnd in rounds:
            xs = [s for s in sessions if s["variant"] == x and s["round"] == rnd]
            ys = [s for s in sessions if s["variant"] == y and s["round"] == rnd]
            if xs and ys:
                ds.append(xs[0]["cases"]["p5_sd8_hold_steady"]["trace_wall_ms"] - ys[0]["cases"]["p5_sd8_hold_steady"]["trace_wall_ms"])
        if ds:
            out["paired"][f"{x}-{y}"] = {"per_round": ds, "median": statistics.median(ds), "sim": sim,
                                         "residual": statistics.median(ds) - sim, "label": "ANALYTIC difference of MEASURED-PHYS"}
    text = json.dumps(out, indent=2)
    if a.out:
        a.out.write_text(text + "\n")
    for k, v in out["absolute"].items():
        print(f"{k:24s} median {v['measured_median']:.3f} SIM {v['sim_point']:.2f} {v['sim_band']} -> {v['verdict']} "
              f"(residual {v['residual']:+.3f}; {v['per_session_hits']} session hits)")
    for k, v in out["paired"].items():
        print(f"{k:6s} hold per round {[round(d, 3) for d in v['per_round']]} median {v['median']:+.3f} vs SIM {v['sim']:+.2f} "
              f"(residual {v['residual']:+.3f})")
    for var, pv in out["per_variant"].items():
        print(var, {c: (round(pv[c]["trace_wall_median"], 3), round(pv[c]["range"], 3), pv[c]["rdram_highwater_max"]) for c in CASES},
              "sched-hold", [round(d, 3) for d in pv["sched_minus_hold_per_session"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

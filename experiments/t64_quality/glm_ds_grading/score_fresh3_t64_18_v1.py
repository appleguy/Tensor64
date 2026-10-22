#!/usr/bin/env python3
"""Score fresh3 t64_18 (SD/PI schedule) per model from each run_meta.json final_json_line.

grade_by (prompts_fresh3_20261021.json sha256 e5ae5554...d5e6, frozen 10:55 PDT 2026-10-21 before any answer): "console measurement
of the first strict-PASS SD-schedule case on g3l2/g4l2 (Tensor64 SOL10 v2 line)". That case is p5_sd8_sched_steady (SOL10 v2 ported,
d6bc9b1), strict PASS 3/3 per build 2026-10-22 06:54-07:28 UTC. Truth = wall period (TOKEN_BEG to next TOKEN_BEG, mean of periods 1-2,
median of 3 sessions), the same decision number as the x5 v6 results the prompt quoted. HIT = measured inside the model's [lo, hi];
abs error = |point - measured|. format / pi_cut_pct were ANALYTIC-only in the prompt and are not graded. Reads only run_meta.json.
"""
import json
import sys
from pathlib import Path

# MEASURED-PHYS: Tensor64-Private/working/heldout_x5_v6_sol10/scores/sol10_v3_score_v1.json (codesign/tools/score_sol10_v3_predictions_v1.py)
MEASURED = {"c4_ms": 568.585, "g4l2_ms": 755.876}
SRC = "docs/research_notes/2026-10-22_sol10_sd_sched_physical_results_v1.md"


def score(root: Path) -> dict:
    out = {}
    for meta in sorted(root.glob("*/run_meta.json")):
        p = json.loads(meta.read_text()).get("prompts", {}).get("t64_18_sd_pi_schedule", {})
        line = p.get("final_json_line")
        if not line:
            out[meta.parent.name] = {"status": "NOT GRADABLE: no final JSON line (" + (p.get("note") or "missing") + ")"}
            continue
        ans, rows = json.loads(line), {}
        for k, m in MEASURED.items():
            pt, lo, hi = ans[k]
            rows[k] = {"answer": [pt, lo, hi], "measured": m, "verdict": "HIT" if lo <= m <= hi else "MISS",
                       "abs_err": round(abs(pt - m), 3)}
        rows["ungraded_analytic"] = {"format": ans.get("format"), "pi_cut_pct": ans.get("pi_cut_pct")}
        out[meta.parent.name] = rows
    return out


if __name__ == "__main__":
    print(json.dumps({"schema": "tensor64-fresh3-t64_18-score-v1", "label": "MEASURED-PHYS", "measured": MEASURED, "src": SRC,
                      "scores": score(Path(sys.argv[1]))}, indent=1))

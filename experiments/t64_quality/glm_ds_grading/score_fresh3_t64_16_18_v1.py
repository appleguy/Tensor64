#!/usr/bin/env python3
"""Score fresh3 t64_16 (S1 scale-up NLL) and t64_18 (SD/PI schedule) per model from each run_meta.json final_json_line.

Grade rules are the prompt file's grade_by fields (prompts_fresh3_20261021.json sha256 e5ae5554...d5e6, frozen 10:55 PDT
2026-10-21 before any answer): t64_16 vs the T64 Lead GPU verdict rows CDB2 / CDB3 / CDB1_s1997, t64_18 vs the console
measurement of the first strict-PASS SD-schedule case on g3l2/g4l2. HIT = measured value inside the model's 80% interval
[lo, hi] (same rule as score_sol11_v1.py fresh3); abs error = |point - measured|. Reads only run_meta.json (no answer text).
"""
import json, sys
from pathlib import Path

# MEASURED-HOST-GPU (WRX80 training, fixed G2-val seed 1996 n1024 general NLL), ULTRA_DECISION_LEDGER.md 2026-10-21 rows.
T64_16 = {
    "a": {"what": "Delta(3x2x3) = CDB2 3.1532 - A2 3.1511", "measured": round(3.1532 - 3.1511, 4), "src": "ledger 11:4x CDB2 VERDICT"},
    "b": {"what": "Delta(5x2x2) = CDB3 3.0990 - A2 3.1511", "measured": round(3.0990 - 3.1511, 4), "src": "ledger 12:2x CDB3 VERDICT"},
    "c": {"what": "Delta_1997(4x2x2) vs A7 3.1489", "measured": None,
          "src": "row CDB1_G4_4x2x2_f1344_s1997 never trained: status 'ready' in codesign_row_backlog_v1.json; its stale_if fired when "
                 "the S1 pick went to CDB3 (the seed-1997 confirm ran on CDB3 instead, ledger 13:4x)"},
}
PICK_APPLIED = ("5x2x2", "s1_pick_rule (frozen 02410f7) applied in ledger 12:2x CDB3 VERDICT; CDB3 952.4 ms MEASURED-PHYS inside "
                "667-1000 ms; confirmed seed 1997 (ledger 13:4x)")
T64_18_STATUS = ("NOT GRADABLE YET: no console measurement of an SD-schedule case on g3l2/g4l2 exists. SOL10 v2 (zd "
                 "20261021-111515-4c6c) delivered a schedule patch + frozen predictions at 11:34 PDT but it was never applied, "
                 "built or run. The CDB3 SD->BRAM lookahead (ledger 17:1x) is g5l2 and a different schedule, so it is not the "
                 "graded case.")

def score(root: Path) -> dict:
    out = {}
    for meta in sorted(root.glob("*/run_meta.json")):
        model = meta.parent.name
        prompts = json.loads(meta.read_text()).get("prompts", {})
        res = {}
        line = prompts.get("t64_16_s1_scaleup_nll", {}).get("final_json_line")
        if line:
            ans = json.loads(line); rows = {}
            for k, ref in T64_16.items():
                pt, lo, hi = ans[k]; m = ref["measured"]
                rows[k] = {"answer": [pt, lo, hi], "measured": m,
                           "verdict": "NOT GRADABLE" if m is None else ("HIT" if lo <= m <= hi else "MISS"),
                           "abs_err": None if m is None else round(abs(pt - m), 4)}
            rows["pick"] = {"answer": ans.get("pick"), "applied": PICK_APPLIED[0],
                            "verdict": "HIT" if ans.get("pick") == PICK_APPLIED[0] else "MISS"}
            res["t64_16"] = rows
        else:
            res["t64_16"] = "NOT GRADABLE: no final JSON line"
        p18 = prompts.get("t64_18_sd_pi_schedule", {})
        res["t64_18"] = {"answer": json.loads(p18["final_json_line"]) if p18.get("final_json_line") else None,
                         "status": T64_18_STATUS if p18.get("final_json_line") else
                         "NOT GRADABLE: no final JSON line (" + (p18.get("note") or "missing") + ")"}
        out[model] = res
    return out

if __name__ == "__main__":
    root = Path(sys.argv[1])
    print(json.dumps({"schema": "tensor64-fresh3-t64_16_18-score-v1", "label_t64_16": "MEASURED-HOST-GPU",
                      "measured": T64_16, "pick_applied": PICK_APPLIED, "scores": score(root)}, indent=1))

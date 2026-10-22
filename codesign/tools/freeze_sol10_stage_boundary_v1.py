#!/usr/bin/env python3
"""Reproduce the pre-physical SOL10 stage-check forecast from frozen CDB3 SIM.

No actual scheduled-stage capture is used. The prior frozen v4 stage_boundaries
arm (SIM, not LLM estimate) is copied unchanged as a new ROM-specific scoring
contract; the model input is unchanged and cannot be backfit from new runs.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
INPUT=ROOT/"benchmarks/n64/heldout_x5_v6/cdb3_g5l2_sched_v4_sim_predictions.json"
OUTPUT=ROOT/"benchmarks/n64/heldout_x5_v6/sol10_stage_g5l2_sim_predictions_v1.json"
ROM_SHA="a64a7d2223306da1ba976c58230979d0e579aef04c4db75ebaf7a2e54c5ca2d1"
def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def make():
    base=json.loads(INPUT.read_text())
    arm=base["rules"]["stage_boundaries"]
    early=arm["branches"]["early"]
    assert arm["p_early"] == 1.0
    assert early["sd_pi_overlap_events"] == 0
    return {
        "schema":"tensor64.sol10.stage_boundary_g5l2.sim_frozen.v1",
        "evidence_class":"SIM_PRE_PHYSICAL; stage-boundary arm already frozen in source; no new-ROM physical data",
        "rom_sha256":ROM_SHA,
        "generator":"codesign/tools/freeze_sol10_stage_boundary_v1.py",
        "source_sim_path":str(INPUT.relative_to(ROOT)),
        "source_sim_sha256":sha(INPUT),
        "source_arm":"rules.stage_boundaries.branches.early",
        "model_assumption":"Main-thread STAGE_BEG checkpoint checks pending && sd_hold && !PI pending; early SD service without overlap.",
        "stage_arm_probability_early":arm["p_early"],
        "predictions":{
            "g5l2":{
                "build":"g5l2","engram":"real","policy":"p5_sd8_sched_steady",
                "wall_ms_token":early["sched_wall_ms"],
                "sched_minus_hold_ms":early["sched_minus_hold_ms"],
                "sd_job_reasons_timed":early["job_reasons_timed"],
                "deadline_hits_timed":early["deadline_hits_timed"],
                "sd_pi_overlap_events":early["sd_pi_overlap_events"]
            }
        },
        "interval80_caveat":"Engineering predictive interval, not calibrated 80% coverage. Before testing, avoid comparing absolute build-dependent offsets across different ROM identities; prefer within-ROM paired hold control.",
        "score_contract":"Wall is mean of TOKEN_BEG periods 1-2 per strict-PASS session. Delta = sched minus hold in the same ROM; score branch and measured events first.",
        "provenance":"Based solely on previously frozen CDB3 v4 SIM stage arm. Existing 3 strict-pass old-schedule traces determine feasibility, not outcome; this target was not fit to any new-stage physical results."
    }

if __name__ == "__main__":
    content=json.dumps(make(),indent=2,sort_keys=True)+"\n"
    OUTPUT.write_text(content)
    print("frozen",OUTPUT,"sha256",hashlib.sha256(content.encode()).hexdigest())
    print("predictions",make()["predictions"])

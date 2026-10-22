#!/usr/bin/env python3
"""Read-only strict-PASS stage-boundary score against frozen SIM.
Runs on g5l2 physical traces; never accesses SC64. Run with capture paths.
"""
import argparse
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

REPO=Path(__file__).resolve().parents[2]
BASE=Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_sol10")
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score_sol10_v3_predictions_v1 import session_metrics

FROZEN=REPO/"benchmarks/n64/heldout_x5_v6/sol10_stage_g5l2_sim_predictions_v1.json"
ROM=BASE/"builds_stage_boundary_g5l2_v1/g5l2/x5v6_g5l2.z64"
CASE="p5_sd8_sched_steady"
HOLD="p5_sd8_hold_steady"
NOSD="p5_steady"
TPS=46875

def hashfile(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def trace_stage(cap):
    rows=list(csv.DictReader((cap/"trace"/f"{CASE}.csv").open()))
    beg=[r for r in rows if r["type"]=="TOKEN_BEG"]
    assert len(beg)==4
    stages=[]
    for j in (1,2,3):
        t0=int(beg[j]["t_ticks"]);t1=int(beg[j+1]["t_ticks"]) if j<3 else 2**63
        w=[r for r in rows if t0<=int(r["t_ticks"])<t1]
        pis=[r for r in w if r["type"]=="PI_COMPLETE" and int(r["arg"])==(124+j)*10+1]
        jobs=[r for r in w if r["type"]=="SD_JOB_BEG"]
        assert len(pis)==1 and len(jobs)==1
        pi,jb=pis[0],jobs[0]
        after=[r for r in w if r["type"]=="STAGE_BEG" and int(pi["t_ticks"])<=int(r["t_ticks"])<int(jb["t_ticks"])]
        assert after
        stages.append({"j":j, "pi_ms":(int(pi["t_ticks"])-t0)/TPS,
                       "first_stage":after[0]["detail"],
                       "first_stage_ms":(int(after[0]["t_ticks"])-t0)/TPS,
                       "sd_begin_ms":(int(jb["t_ticks"])-t0)/TPS})
    return stages

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("captures",nargs="+",type=Path)
    ap.add_argument("--output",required=True,type=Path)
    args=ap.parse_args()
    frozen=json.loads(FROZEN.read_text())
    pred=frozen["predictions"]["g5l2"]
    actualhash=hashfile(ROM)
    assert actualhash==frozen["rom_sha256"]
    strict=[]
    for cap in args.captures:
        item=session_metrics(cap)
        assert item["rom_sha256"]==actualhash
        c=item["cases"]
        wall=lambda k:c[k]["wall_ms"]
        strict.append({"capture":str(cap),"capture_strict_sha256":hashfile(cap/"strict.json"),
         "rom_sha256":actualhash,"wall_ms":{k:wall(k) for k in (NOSD,HOLD,CASE)},
         "delta_sched_minus_hold_ms":wall(CASE)-wall(HOLD),
         "delta_sched_minus_nosd_ms":wall(CASE)-wall(NOSD),
         "rdram_highwater_bytes":max(c[x]["rdram_highwater_bytes"] for x in c),
         "ring_fence_wait_ms":c[CASE]["fence_ms"],
         "sd_job_ms":c[CASE]["sd_job_ms"],
         "sd_pi_wait_ms_max":c[CASE]["sd_pi_wait_ms_max"],
         "sd_pi_overlaps":c[CASE]["sd_pi_overlaps"],
         "deadline_hits":c[CASE]["deadline_hits"],
         "job_reasons":c[CASE]["job_reasons"],
         "stage_checkpoints":trace_stage(cap)})
    delta=[s["delta_sched_minus_hold_ms"] for s in strict]
    sched=[s["wall_ms"][CASE] for s in strict]
    hold=[s["wall_ms"][HOLD] for s in strict]
    iv=pred["sched_minus_hold_ms"]["interval80"]
    walliv=pred["wall_ms_token"]["interval80"]
    out={
      "schema":"tensor64.sol10.stage_boundary.g5l2.physical_score.v1",
      "status":"MEASURED-PHYS strict PASS only",
      "frozen_sim_path":str(FROZEN.relative_to(REPO)),"frozen_sim_sha256":hashfile(FROZEN),
      "rom_sha256":actualhash,"strict_pass_sessions":len(strict),
      "session_results":strict,
      "summary":{
         "scheduled_wall_ms":statistics.median(sched),"scheduled_spread_ms":[min(sched),max(sched)],
         "hold_wall_ms":statistics.median(hold),"hold_spread_ms":[min(hold),max(hold)],
         "paired_sched_minus_hold_ms":statistics.median(delta),"paired_spread_ms":[min(delta),max(delta)],
         "sim_delta_point_ms":pred["sched_minus_hold_ms"]["point"],
         "sim_delta_interval80_ms":iv,
         "delta_sim_error_ms":statistics.median(delta)-pred["sched_minus_hold_ms"]["point"],
         "delta_sim_interval_hit":iv[0]<=statistics.median(delta)<=iv[1],
         "sim_scheduled_wall_ms":pred["wall_ms_token"]["point"],
         "sim_scheduled_interval80_ms":walliv,
         "wall_sim_error_ms":statistics.median(sched)-pred["wall_ms_token"]["point"],
         "wall_sim_interval_hit":walliv[0]<=statistics.median(sched)<=walliv[1],
         "zero_sd_pi_overlap":all(s["sd_pi_overlaps"]==0 for s in strict),
         "zero_sd_deadlines":all(s["deadline_hits"]==[0,0,0,0] for s in strict),
         "all_stages_before_sd":all(t["first_stage_ms"]<t["sd_begin_ms"] for s in strict for t in s["stage_checkpoints"]),
         "rdram_max":max(s["rdram_highwater_bytes"] for s in strict),
         "sim_rule_expected_reasons":pred["sd_job_reasons_timed"],
      },
      "caveat":"Within-ROM strict-PASS paired comparisons only; original SIM freeze predates all captures."
    }
    args.output.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print(json.dumps(out["summary"],indent=2))
if __name__=="__main__":
    main()

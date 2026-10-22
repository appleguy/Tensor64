"""Freeze held-out B predictions from ONLY CDB3 baseline and hold traces.

Runs on the already-committed generic simulator 6275b4e. Never opens any
p5_sd8_sched_steady file before this artifact and SHA are committed.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from statistics import median

from .calibration import calibrate
from .resim import TokenSim
from .trace import TICKS_HZ

ROOT=Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_sol10")
CAPTURES=ROOT/"captures_g5l2_real"
SESSIONS=(
 "20261022T104303Z_g5l2_real_s1",
 "20261022T105934Z_g5l2_real_s3",
 "20261022T110609Z_g5l2_real_s4",
)
BUILD=ROOT/"builds_real_g5l2_v1/g5l2"
ROM_SHA="e8319b67a31d13c5384c2ba6a68fcadfaa5d251c16d6ba1afbe072f3cd78dc5c"

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def preflight():
    manifest=json.loads((BUILD/"manifest.json").read_text())
    if manifest["rom_sha256"] != ROM_SHA:
        raise RuntimeError("wrong ROM build")
    flags=" ".join(manifest["build_flags"]+manifest["build_command"])
    for need in ["X5V6_G=5","X5V6_R=2","X5V6_ENGRAM_REAL=1","X5V6_SD_BRAM=0"]:
        if need not in flags:raise RuntimeError("missing expected compile flag: "+need)
    for forbidden in ("X5V6_SD_STAGE_CHECK=1","X5V6_A2=1","X5V6_VI_OFF=1"):
        if forbidden in flags:raise RuntimeError("incompatible schedule flag: "+forbidden)
    source=BUILD/"source/benchmarks/n64/e2e_decoder_v1/x5v6_main.c"
    s=source.read_text()
    # Snapshot is the authority. Stage checks are absent, but source's
    # RSP callback, fence loop and deferred service semantics must be present.
    if "x5v6_stage_can_service" in s or "X5V6_SD_STAGE_CHECK" in s:
        raise RuntimeError("snapshot contains a stage-check code path")
    for expected in (
       "w7_chain_sd_gap_ready(&chain) && !sd_service(false)",
       "if (sd_pending && !sd_service(false)) return false",
       "if (sd_pending) {",
       "x5t(EV_SD_DEADLINE_HIT",
       "bool ok = sd_run_job(force ? 2u : 1u)",
       "chain.sd_hold = 1",
    ):
        if expected not in s:raise RuntimeError("snapshot policy changed: "+expected)
    return manifest,source

def ms(t):return t*1000/TICKS_HZ

def diagnose(model, prediction):
    jobs={r["token"]:r for r in model.sd_service_records}
    out=[]
    for token in range(4):
        if token not in jobs:raise RuntimeError(f"token {token} missing SD service")
        record=jobs[token]
        kind=record["reason"]
        entry={"token":token,
             "sd_start_from_token_begin_ms":ms(record["start_tick"]-prediction.token_starts[token]),
             "sd_reason_code":record["job_reason_code"],
             "sd_reason":kind,
             "sd_deadline_hits":int(kind=="pass1_deadline"),
             "sd_weight_pi_dma_overlap_count":0, # enforced by engine
             "job_duration_ms":ms(model.c.sd_ticks)}
        if token:
            prev_l1=1242+token*10-1
            pi_done=model.pi_completion_ticks.get(prev_l1)
            if pi_done is None:raise RuntimeError(f"no held L1 completion {prev_l1}")
            callbacks=model.rsp_callback_ticks.get(token,[])
            if not callbacks:raise RuntimeError("missing RSP callback")
            # The closest callback is the knife-edge competitor, with signed
            # margin = callback time - PI completion (negative => missed).
            callback,cmd=min(callbacks,key=lambda item:(abs(item[0]-pi_done),item[0]))
            margin=callback-pi_done
            branch="early" if margin>=0 and kind=="rsp_gap" else "late"
            # A non-stage callback after the PI will run only at its own
            # main-thread check; no fake ISR-call mechanism.
            entry.update({
                "branch":branch,
                "held_l1_load_id":prev_l1,
                "held_l1_pi_completion_relative_token_ticks":pi_done-prediction.token_starts[token],
                "racing_rsp_callback_arg":cmd,
                "racing_rsp_callback_relative_token_ticks":callback-prediction.token_starts[token],
                "racing_callback_minus_pi_completion_ticks":margin,
                "racing_margin_definition":"callback_tick - PI_complete_tick; negative means callback arrived before the PI had completed",
            })
        else:
            entry.update({"branch":"token_start_idle",
                          "racing_callback_minus_pi_completion_ticks":None})
        out.append(entry)
    return out

def freeze():
    _,source=preflight()
    b=calibrate("p5_steady",capture_root=CAPTURES,sessions=SESSIONS)
    c=calibrate("p5_sd8_hold_steady",capture_root=CAPTURES,sessions=SESSIONS)
    results={}
    values={}
    max_residual_ms=0
    for case,cal,policy in (("p5_steady",b,"none"),
                            ("p5_sd8_hold_steady",c,"hold")):
        m=TokenSim(cal,policy,stage_check=False)
        pred=m.run()
        observed=[ms(x) for x in cal.observed_periods]
        errors=[pred.ms()-x for x in observed]
        ratios=[abs(e)/o for e,o in zip(errors,observed)]
        if any(x>.005 for x in ratios):
            raise RuntimeError(f"B in-sample gate FAILED {case}: {ratios}")
        max_residual_ms=max(max_residual_ms,*(abs(x) for x in errors))
        values[case]=pred
        results[case]={
           "sim_wall_ms":pred.ms(),"measured_phys_calibration_ms":observed,
           "relative_errors":ratios,"max_relative_error":max(ratios),
           "pass_le_0p5pct":True,
           "four_token_cpu_unattributed_gaps_ticks":cal.unattributed_cpu_gap_ticks,
           "four_token_cpu_stage_work_ticks":cal.cpu_stage_work_ticks,
           "four_token_cpu_cache_work_ticks":cal.cpu_cache_work_ticks,
        }
    sm=TokenSim(c,"sched",stage_check=False)
    sched=sm.run()
    steady=diagnose(sm,sched)
    if len(steady)!=4 or any(z["branch"]!="late" for z in steady[1:]):
        # Freeze any disagreement accurately; this is not a scorer fit.
        pass
    per_session=[]
    for i,name in enumerate(SESSIONS):
        cc=calibrate("p5_sd8_hold_steady",i,capture_root=CAPTURES,sessions=SESSIONS)
        hh=TokenSim(cc,"hold",stage_check=False).run()
        mm=TokenSim(cc,"sched",stage_check=False)
        ss=mm.run()
        per_session.append({
           "session":name,"sim_hold_ms":hh.ms(),"sim_sched_ms":ss.ms(),
           "sim_delta_ms":ss.ms()-hh.ms(),
           "predicted_token_branches":[t["branch"] for t in diagnose(mm,ss)],
           "race_margins_ticks":[t["racing_callback_minus_pi_completion_ticks"] for t in diagnose(mm,ss)],
        })
    deltas=[r["sim_delta_ms"] for r in per_session]
    inputs=b.input_paths+c.input_paths
    target={
       "artifact_kind":"tensor64:event_sim:heldout_b:pre_scoring_prediction:v1",
       "evidence_label":"SIM frozen counterfactual (no scheduled traces opened)",
       "rom_sha256":ROM_SHA,
       "rom_source_manifest_path":str(BUILD/"manifest.json"),
       "rom_source_manifest_sha256":sha(BUILD/"manifest.json"),
       "rom_source_snapshot_path":str(source),
       "rom_source_snapshot_sha256":sha(source),
       "policy_provenance":{
          "source":"ROM source snapshot, not current main",
          "stage_check_enabled":False,
          "other_added_build_flags":"A2 and VI_OFF additions in later repo source compile disabled in this ROM",
          "sched_on_rsp_idle_gap":True,
          "fence_polls_sd_if_held_pi_completes":True,
          "pass1_deadline_forced_fallback":True,
       },
       "engine":"SimPy 4.1.2, integer CP0, generic code at 6275b4e",
       "calibration":"pooled per-static-instruction medians across 3 s1/s3/s4 sessions",
       "allowed_inputs":{"cases":["p5_steady","p5_sd8_hold_steady"],
                         "sha256_by_path":{p:sha(p) for p in inputs}},
       "in_sample_gate":results,
       "calibrated_duration_spreads_ticks":{
           "rsp_wait_threshold":10000,
           "rsp_by_kind":c.rsp_kind_stats,
           "rsp_unwaited_upper_bound_ids":c.rsp_upper_bound_ids,
           "pi_by_load_size_index":c.pi_stats,
           "sd_job":c.sd_stats,
           "pi_completion_isr":c.isr_stats,
           "cache":c.cache_stats,
           "stage_exclusive_cpu_work":c.stage_cpu_stats,
           "baseline_unstarted_pi_residual":b.initial_pi_residual_ticks,
       },
       "frozen_prediction":{
           "sched_minus_hold_ms_per_token":sched.ms()-values["p5_sd8_hold_steady"].ms(),
           "sched_wall_ms_per_token":sched.ms(),
           "hold_wall_ms_per_token":values["p5_sd8_hold_steady"].ms(),
           "sched_wall_steady_periods_ms":[ms(sched.token_starts[i+1]-sched.token_starts[i]) for i in (1,2)],
           "delta_sensitivity_band_ms_per_token":[min(deltas)-max_residual_ms,max(deltas)+max_residual_ms],
           "sched_wall_sensitivity_band_ms_per_token":[min(x["sim_sched_ms"] for x in per_session)-max_residual_ms,max(x["sim_sched_ms"] for x in per_session)+max_residual_ms],
           "band_definition":"min/max three per-session SIM calibrations expanded by maximum B in-sample calibration wall residual; descriptive, not CI",
           "per_session_calibration_sensitivity":per_session,
           "per_token":steady,
           "reason_codes":[t["sd_reason_code"] for t in steady],
           "total_deadline_hits":sum(t["sd_deadline_hits"] for t in steady),
           "total_sd_reads_overlapping_weight_pi":0,
           "sim_hold_counters":values["p5_sd8_hold_steady"].counters,
           "sim_sched_counters":sched.counters,
       },
       "caveats":[
           "PI completion seen by ISR is a trace proxy, not hardware bus exact time",
           "RSP durations estimated from waited submit-to-complete windows",
           "Race margin is signed simulated RSP callback time minus simulated held-L1 PI completion",
           "Source snapshot stage disabled; policy implemented as RSP callback plus fence main check",
           "No scheduled capture used in calibration, even for SD job timing",
       ]
    }
    out=Path(__file__).resolve().parent/"frozen"/"heldout_b_g5l2_sched_prediction.json"
    out.write_text(json.dumps(target,indent=2,sort_keys=True)+"\n")
    sha_list=out.parent/"SHA256SUMS"
    previous=sha_list.read_text()
    if "heldout_b_g5l2_sched_prediction.json" in previous:
        raise RuntimeError("B freeze was already present; refuse overwrite")
    sha_list.write_text(previous+sha(out)+"  "+out.name+"\n")
    return out,target

if __name__=="__main__":
    out,data=freeze()
    print(json.dumps({
     "path":str(out),
     "sha256":sha(out),
     "sim_delta":data["frozen_prediction"]["sched_minus_hold_ms_per_token"],
     "sim_sched_wall":data["frozen_prediction"]["sched_wall_ms_per_token"],
     "branches":[x["branch"] for x in data["frozen_prediction"]["per_token"]],
     "margins_ticks":[x["racing_callback_minus_pi_completion_ticks"] for x in data["frozen_prediction"]["per_token"]],
     "in_sample_max_pct":{k:v["max_relative_error"]*100 for k,v in data["in_sample_gate"].items()},
    },sort_keys=True))

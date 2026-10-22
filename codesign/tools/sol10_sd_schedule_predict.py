#!/usr/bin/env python3
"""SOL10 phase-model predictions, reproducibly frozen before any hardware session.

Interval80 is an engineering 80%-target predictive envelope, not empirically
calibrated coverage; v4 calibration sweeps and timing variation dominate.
Baseline RSP poll phase comes from pre-intervention held X5v6 traces.
"""
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import x5v6_phase_model_v3 as M

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "benchmarks/n64/heldout_x5_v6/sol10_v3_sim_predictions.json"
CAPTURE_ROOT = Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6/captures")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make():
    v4_resid = M.validate()["max_abs_resid_pct"]
    rows = {}
    for name, (g, loops) in ((k, M.BUILDS[k]) for k in ("g3l2", "g4l2", "g5l2")):
        o = {"steady_gap_ms": M.STEADY_GAP_MS}
        result = M.simulate("f1344", "p5_sd8_sched", "steady", o, groups=g, loops=loops)
        s = result["_sim"]
        case = M.predict_case("f1344", "p5_sd8_sched", "steady", v4_resid,
                              groups=g, loops=loops, gap_ms=M.STEADY_GAP_MS, extended=True)
        recs = result["tokens"][1:3]
        ring = sum(sum(x["waits_ms"]) for x in recs) / 2
        jobs = [s.job_log[x["pos"]] for x in recs]
        dur = sum(end-start for start, end, _ in jobs) / 2
        exposed = sum(x["sd_pi_wait_ms"] for x in recs) / 2
        # The model's sweep envelope is the wall interval. Ring intervals use
        # the same 1.5% model residual floor and explicit +/-0.2ms RSP phase
        # perturbations; they are predictive, not confidence intervals.
        ring_variants = [ring]
        for shift in (-0.2, 0.2):
            v = M.simulate("f1344", "p5_sd8_sched", "steady",
                           {**o, "rsp_phase_shift_ms": shift}, groups=g, loops=loops)
            ring_variants.append(sum(sum(x["waits_ms"]) for x in v["tokens"][1:3])/2)
        ring_lo = min(min(ring_variants), ring*0.985)
        ring_hi = max(max(ring_variants), ring*1.015)
        rows[name] = {
            "build":name, "case":"p5_sd8_sched_steady", "engram":"standin" if name != "g5l2" else "real_pending_gate",
            "wall_ms_token": {"point":result["wall_period_ms"],
                               "interval80":[max(2*g*s.D+dur,case["wall_period_ms"]["interval"][0]),
                                             case["wall_period_ms"]["interval"][1]],
                               "serialized_bus_floor_ms":2*g*s.D+dur},
            "sd_read_job_ms": {"point":dur, "interval80":[dur*0.985,dur*1.015]},
            "exposed_sd_pi_wait_ms": {"point":exposed, "interval80":[0, max(0.2,exposed*1.015)]},
            "ring_fence_wait_ms": {"point":ring,"interval80":[ring_lo,ring_hi]},
            "deadline_hits_timed": [x["deadline_hits"] for x in result["tokens"]],
            "sd_job_reasons_timed":[s.job_log[x["pos"]][2] for x in result["tokens"]],
            "rsp_first_pi_idle_callback_phase_ms":M.SOL10_RSP_POLL_PHASE_MS[g],
            "rsp_phase_is_extrapolated": g==5,
            "sim_l2_issue_after_sd_job":all(s.issue[x["pos"]*2*g+2]>=s.job_log[x["pos"]][1]-1e-9 for x in recs),
            "sim_sd_pi_overlap_events":sum(1 for a,b,_ in s.job_log for c,d in s.dma_log if a<d and b>c),
        }
    traces = {}
    for b, stamp in (("g3l2","20261021-095649_s1_g3l2"),("g4l2","20261021-095932_s1_g4l2")):
        rel = f"{stamp}/trace/p5_sd8_hold_steady.csv"
        p = CAPTURE_ROOT/rel
        traces[b] = {"path":str(p),"sha256":digest(p)}
    return {"schema":"tensor64.sol10_v3.sim_frozen.v1",
            "status":"ANALYTIC_PRE_PHYSICAL",
            "generator":"codesign/tools/sol10_sd_schedule_predict.py",
            "model":"codesign/tools/x5v6_phase_model_v3.py",
            "model_basis":"pre-intervention X5v6 PI/SD capture callback phases + calibrated x5v4 model",
            "phase_capture_baselines":traces,
            "interval80_caveat":"Engineering predictive target interval from fixed v4 in-sample residual floor and model sweeps; empirical 80 percent coverage has NOT been established.",
            "g5l2_caveat":"Callback phase borrowed from g4; default simulator Engram stand-in is not calibrated to CDB3 real Engram; not a gated runtime prediction.",
            "cases":rows}


if __name__ == "__main__":
    data = make()
    contents=json.dumps(data,sort_keys=True,indent=2)+"\n"
    DEST.write_text(contents)
    print("SOL10 SIM predictions:",DEST,"sha256:",hashlib.sha256(contents.encode()).hexdigest())
    for k,v in data["cases"].items():
        print(k,"wall",v["wall_ms_token"],"ring",v["ring_fence_wait_ms"])

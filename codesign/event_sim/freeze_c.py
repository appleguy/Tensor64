"""C freeze: permitted P1G/P2G hold+steady calibration ONLY.

DO NOT import/read physical_results, P3 or P3p trace directories here.
P3/P3p source and manifest are read only for policy provenance.
"""
from __future__ import annotations
from pathlib import Path
from statistics import median
import hashlib,json
from .calibration import calibrate
from .resim import TokenSim
from .router_extension import RouterPlacement,router_calibration

ROOT=Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe")
CROOT=ROOT/"captures"
P1=("20261022T162608Z_P1gap_r1","20261022T164259Z_P1gap_r2",
    "20261022T165018Z_P1gap_r3","20261022T173131Z_P1gap_r4",
    "20261022T180050Z_P1gap_r5")
P2=("20261022T161845Z_P2gap_r1","20261022T163536Z_P2gap_r2",
    "20261022T165736Z_P2gap_r3")
BUILDS={
    "P1G":("build_p1_gap_v1/g5l2","55bc4288"),
    "P2G":("build_p2_gap_v2/g5l2","100c0a3f"),
    "P3":("build_p3_defer_v1/g5l2","b173a034"),
    "P3p":("build_p3p_v1/g5l2","560002b6"),
}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ms(t):return t/46875

def preflight():
    out={}
    for tag,(rel,prefix) in BUILDS.items():
        parent=ROOT/rel
        manifest=parent/"manifest.json"
        j=json.loads(manifest.read_text())
        flags=j["build_command"]+j["build_flags"]
        src=parent/"source/benchmarks/n64/e2e_decoder_v1"
        main=src/"x5v6_main.c"
        router=src/"x5v6_router_defer.h"
        actual=j.get("rom_sha256","")
        if not actual.startswith(prefix):raise RuntimeError(f"ROM mismatch {tag} {actual}")
        flags_text=" ".join(flags)
        for flag in ("X5V6_G=5","X5V6_R=2","X5V6_MOE_E=10","X5V6_A2=1"):
            if flag not in flags_text:raise RuntimeError(f"{tag} missing {flag}")
        if "X5V6_SD_STAGE_CHECK=1" in flags_text:raise RuntimeError("unexpected stage check")
        should_defer=tag in ("P3","P3p")
        if ("X5V6_A2_ROUTER_DEFER=1" in flags_text)!=should_defer:
            raise RuntimeError(f"wrong router placement flag {tag}")
        if "X5V6_MOE_ROUTER_GEMV="+("0" if tag=="P1G" else "1") not in flags_text:
            raise RuntimeError(f"wrong FP32 router flag {tag}")
        if tag=="P3p" and "X5V6_TEXT_PAD=12288" not in flags_text:
            raise RuntimeError("layout-control P3p missing text pad")
        source_text=main.read_text()
        if should_defer:
            for expected in (
                "router_chunk(); router_stats.wait_chunks++",
                "while (router_job.active) { router_chunk(); router_stats.forced_chunks++; }",
                "route_known(unsigned tok, unsigned idx)",
                "x5v6_router_begin(&router_job, x, LOADS_PER_STEP)",
                "router_finish();",
                "X5V6_A2_ROUTER_DEFER",
            ):
                if expected not in source_text:raise RuntimeError(f"defer source mismatch {tag} {expected}")
            if not router.exists():raise RuntimeError(f"missing defer header {tag}")
            head=router.read_text()
            for expected in ("512u / X5V6_ROUTER_CHUNK","2u * X5V6_G * X5V6_MOE_E",
                             "++j->e < X5V6_MOE_E","j->done = ++j->l"):
                if expected not in head:raise RuntimeError(f"defer header mismatch {tag} {expected}")
            if "X5V6_ROUTER_CHUNK=" in flags_text:
                raise RuntimeError("chunk size unexpectedly overridden")
        out[tag]={"manifest_path":str(manifest),"manifest_sha256":sha(manifest),
                  "main_path":str(main),"main_sha256":sha(main),
                  "router_header_sha256":sha(router) if router.exists() else None,
                  "rom_sha256":actual,"build_flags":flags}
    # Precisely the same source program between P3 and P3p; only text pad and
    # header default-constant wrapper differ, giving no event-SIM layout input.
    if out["P3"]["main_sha256"]!=out["P3p"]["main_sha256"]:
        raise RuntimeError("P3/P3p executable program sources differ")
    if out["P1G"]["main_sha256"]!=out["P2G"]["main_sha256"]:
        raise RuntimeError("P1G/P2G main sources differ")
    return out

def run(cal,placement,router):
    ext=None if placement=="baseline" else RouterPlacement(router,placement)
    model=TokenSim(cal,"hold",stage_check=False,extension=ext)
    result=model.run()
    issues={int(msg.split(":")[-1]):t for t,msg in result.timeline if msg.startswith("pi:issue:")}
    boundary=[]
    for token in (1,2):
        k=1240+10*token+1
        if k not in model.pi_completion_ticks or k+1 not in issues:
            raise RuntimeError("boundary L1 or L2 missing")
        done=model.pi_completion_ticks[k]
        issue=issues[k+1]
        boundary.append({"token":token,
             "held_l1_done_to_l2_issue_pi_idle_ms":ms(issue-done),
             "held_l1_pi_done_relative_token_ms":ms(done-result.token_starts[token]),
             "l2_pi_issue_relative_token_ms":ms(issue-result.token_starts[token])})
    return result,{"pi_idle_token_boundary_gap_ms":boundary,
        "pi_idle_gap_mean_ms":median(z["held_l1_done_to_l2_issue_pi_idle_ms"] for z in boundary),
        "router":ext.facts(model) if ext else None}

def freeze():
    sources=preflight()
    calibration={}
    for case in ("p5_steady","p5_sd8_hold_steady"):
        calibration["P1G_"+case]=calibrate(case,capture_root=CROOT,sessions=P1)
        calibration["P2G_"+case]=calibrate(case,capture_root=CROOT,sessions=P2)
    insample={}
    largest_err=0
    for case,policy in (("p5_steady","none"),("p5_sd8_hold_steady","hold")):
        c=calibration["P1G_"+case]
        result=TokenSim(c,policy,stage_check=False).run()
        physical=[ms(x) for x in c.observed_periods]
        error=max(abs(result.ms()-x)/x for x in physical)
        largest_err=max(largest_err,max(abs(result.ms()-x) for x in physical))
        if error>0.005:raise RuntimeError("P1G 0.5% gate failed "+case)
        insample[case]={"sim_ms":result.ms(),"measured_phys_ms":physical,
          "max_relative_error":error,"pass_le_0p5pct":True}
    router=router_calibration(calibration["P1G_p5_sd8_hold_steady"],
                              calibration["P2G_p5_sd8_hold_steady"])
    steady_router=router_calibration(calibration["P1G_p5_steady"],
                                     calibration["P2G_p5_steady"])
    p1,details_p1=run(calibration["P1G_p5_sd8_hold_steady"],"baseline",router)
    p2,details_p2=run(calibration["P1G_p5_sd8_hold_steady"],"block",router)
    p3p,details_p3p=run(calibration["P1G_p5_sd8_hold_steady"],"defer",router)
    sensitivity=[]
    for i in range(len(P1)):
        ci=calibrate("p5_sd8_hold_steady",i,capture_root=CROOT,sessions=P1)
        for j in range(len(P2)):
            cj=calibrate("p5_sd8_hold_steady",j,capture_root=CROOT,sessions=P2)
            try:
                rt=router_calibration(ci,cj)
                bb,_=run(ci,"baseline",rt)
                bp,_=run(ci,"block",rt)
                dp,_=run(ci,"defer",rt)
            except Exception as e:
                raise RuntimeError(f"per-session sensitivity resim P1 {i} P2 {j}: {e}") from e
            sensitivity.append({"P1G_session":P1[i],"P2G_session":P2[j],
                "router_block_ticks":rt["router_ticks_median"],
                "p2g_delta_ms":bp.ms()-bb.ms(),
                "p3p_delta_ms":dp.ms()-bb.ms(),
                "hold_p1g_ms":bb.ms()})
    def band(key):
        vals=[z[key] for z in sensitivity]
        return [min(vals)-largest_err,max(vals)+largest_err]
    result={
     "kind":"tensor64:event_sim:v1:heldout_C_source_calibrated_frozen",
     "label":"SIM PRE-REGISTERED, before reading P3/P3p captures or physical results note",
     "source_snapshots":sources,
     "policy_model":"P2G one FP32 512x10 CPU router block at g0r0l0; P3/P3p 400 128-element chunks during PI fence poll while held, per-layer 40-chunk route issuance gate, token_end forced remainder; P3p text pad differs from P3 code layout",
     "model_commit_before_freeze":"3f6a2ffd6728ac82b29db18e21eea6433ef098c0",
     "calibration_mode":"P1G hold/steady r1-r5 for all non-router durations; P2G hold/steady r1-r3 only for 4 program-order router block increments; hold-specific median calibrated for hold prediction",
     "allowlisted_inputs_only":{
        "cases":["p5_steady","p5_sd8_hold_steady"],
        "P1G_sessions":P1,"P2G_sessions":P2,
        "input_sha256":{str(p):sha(p) for c in calibration.values() for p in c.input_paths}},
     "router_calibration":{"hold":router,"steady_cross_check":steady_router,
         "weight_placement_assumption":"P2G-P1G excess CPU block is divided equally by 400 fixed 128-element dot chunks, with exact integer remainder; setup+per-layer overhead is not separately observable in allowed traces. No case-specific timing knobs."},
     "in_sample_gate":insample,
     "prediction":{
       "P1G_hold_ms":p1.ms(),
       "P2G_hold_ms":p2.ms(),
       "P3p_hold_ms":p3p.ms(),
       "P3_hold_ms_NO_LAYOUT_MODEL":p3p.ms(),
       "P2G_minus_P1G_ms_SEMI_HELD_OUT":p2.ms()-p1.ms(),
       "P3p_minus_P1G_ms_HELD_OUT":p3p.ms()-p1.ms(),
       "P3_minus_P1G_ms_NO_LAYOUT_MODEL":p3p.ms()-p1.ms(),
       "P1G_hold_sensitivity_band_ms":band("hold_p1g_ms"),
       "P2G_delta_sensitivity_band_ms":band("p2g_delta_ms"),
       "P3p_delta_sensitivity_band_ms":band("p3p_delta_ms"),
       "band_method":"15 P1G/P2G calibration-session combinations min/max, expanded by largest P1G in-sample SIM wall residual. Not a statistical CI.",
       "cases":{
          "P1G":{"sim_hold_ms":p1.ms(),**details_p1},
          "P2G":{"sim_hold_ms":p2.ms(),**details_p2},
          "P3p":{"sim_hold_ms":p3p.ms(),**details_p3p},
          "P3":{"sim_hold_ms":p3p.ms(),"layout_effect":"UNMODELED: same prediction and router event placement as P3p",**details_p3p},
       },
     },
     "limits":["P2G block scalar calibrated from hold-case per-token stage seam; no directly observed individual 128-element chunk durations",
       "PI idle reported as held load L1 completion to load L2 issue after the token-boundary preload, not last-load-to-next-load tiny ISR gap",
       "No I-cache/layout input; P3 and P3p must freeze identical predictions",
       "No P3 or P3p trace or measured-result note read during freeze",
       "Simulated router work occurring under a PI fence may consume ISR preemptions but cannot reduce PI busy time"],
    }
    target=Path(__file__).parent/"frozen/heldout_c_a2_router_prediction.json"
    if target.exists():raise RuntimeError("C artifact exists: no overwrite")
    target.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    checksums=target.parent/"SHA256SUMS"
    if "heldout_c_a2_router_prediction.json" in checksums.read_text():
        raise RuntimeError("C SHA entry already exists")
    with checksums.open("a") as f:f.write(sha(target)+"  "+target.name+"\n")
    return target,result
if __name__=="__main__":
    target,j=freeze()
    print(json.dumps({"target":str(target),"sha256":sha(target),
      "P1G":j["prediction"]["P1G_hold_ms"],"P2G":j["prediction"]["P2G_hold_ms"],
      "P3p":j["prediction"]["P3p_hold_ms"],
      "P2_delta":j["prediction"]["P2G_minus_P1G_ms_SEMI_HELD_OUT"],
      "P3p_delta":j["prediction"]["P3p_minus_P1G_ms_HELD_OUT"],
      "P3p_chunks":j["prediction"]["cases"]["P3p"]["router"]["per_token_chunks"],
      "insample":j["in_sample_gate"]},sort_keys=True))

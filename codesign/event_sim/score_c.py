"""C post-freeze scorer. NO P3/P3p files can be opened before Git freeze audit."""
from __future__ import annotations
import csv,hashlib,json,subprocess
from dataclasses import replace
from pathlib import Path
from statistics import median
from .calibration import calibrate
from .resim import TokenSim
from .router_extension import RouterPlacement,router_calibration
from .freeze_c import CROOT,P1,P2,ROOT

FREEZE_COMMIT="42117c1970f83ec4630f290d9b12e3055b7af317"
FREEZE_RELPATH="codesign/event_sim/frozen/heldout_c_a2_router_prediction.json"
P3=("20261022T170934Z_P3_r1","20261022T171653Z_P3_r2","20261022T172412Z_P3_r3")
P3P=("20261022T173854Z_P3p_r1","20261022T174612Z_P3p_r2","20261022T175331Z_P3p_r3")
SESSIONS={"P1G":P1,"P2G":P2,"P3":P3,"P3p":P3P}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ms(t):return t/46875

def raw_capture(case,session):
    path=CROOT/session/"trace"/"p5_sd8_hold_steady.csv"
    strict=CROOT/session/"strict.json"
    assert json.loads(strict.read_text()).get("passed") is True
    with path.open(newline="") as f: rows=list(csv.DictReader(f))
    starts=[int(z["t_ticks"]) for z in rows if z["type"]=="TOKEN_BEG"]
    ends=[int(z["t_ticks"]) for z in rows if z["type"]=="TOKEN_END"]
    if len(starts)!=4 or len(ends)!=4:
        raise RuntimeError(f"not four completed tokens {session}")
    wall=ms((starts[3]-starts[1])/2)
    gap=[]
    for t in (1,2):
        l1=1240+10*t+1;l2=l1+1
        complete=next((int(z["t_ticks"]) for z in rows if
                       z["type"]=="PI_COMPLETE" and int(z["arg"])==l1),None)
        issue=next((int(z["t_ticks"]) for z in rows if
                      z["type"]=="PI_ISSUE" and int(z["arg"])==l2),None)
        if complete is None or issue is None:raise RuntimeError(f"missing boundary PI {session}:{t}")
        gap.append(ms(issue-complete))
    return {"session":session,"strict_pass":True,"case":case,
        "path":str(path),"sha256":sha(path),"strict_sha256":sha(strict),
        "sim_independent_measured_phys_hold_ms":wall,
        "measured_phys_boundary_gap_per_steady_token_ms":gap}

def score():
    repo=Path(__file__).resolve().parents[2]
    p=repo/FREEZE_RELPATH
    frozen_bytes=subprocess.check_output(["git","show",f"{FREEZE_COMMIT}:{FREEZE_RELPATH}"],cwd=repo)
    if p.read_bytes()!=frozen_bytes:raise RuntimeError("C freeze modified after committing")
    sums=(p.parent/"SHA256SUMS").read_text().splitlines()
    entry=next(z for z in sums if "heldout_c_a2_router_prediction.json" in z)
    if entry.split()[0]!=sha(p):raise RuntimeError("C SHA mismatch")
    freeze=json.loads(frozen_bytes)
    readings={k:[raw_capture(k,s) for s in ss] for k,ss in SESSIONS.items()}
    physical_medians={k:median(z["sim_independent_measured_phys_hold_ms"] for z in v) for k,v in readings.items()}
    paired={}
    for kind in ("P2G","P3","P3p"):
        diffs=[readings[kind][i]["sim_independent_measured_phys_hold_ms"]
               - readings["P1G"][i]["sim_independent_measured_phys_hold_ms"] for i in range(3)]
        paired[kind]={"per_paired_round_ms":diffs,"median_ms":median(diffs)}
    f=freeze["prediction"]
    sim_holds={"P1G":f["P1G_hold_ms"],"P2G":f["P2G_hold_ms"],
                "P3":f["P3_hold_ms_NO_LAYOUT_MODEL"],"P3p":f["P3p_hold_ms"]}
    wall_error={}
    for name,sim in sim_holds.items():
        physical=physical_medians[name]
        wall_error[name]={"sim_hold_ms":sim,"physical_hold_median_ms":physical,
           "signed_sim_minus_phys_ms":sim-physical,
           "absolute_relative_error_pct":100*abs(sim-physical)/physical,
           "pass_0p5pct":abs(sim-physical)/physical<=.005,
           "judge":"reported_only_no_layout_input" if name=="P3" else "judged"}
    p2=paired["P2G"]["median_ms"]
    p3p=paired["P3p"]["median_ms"]
    e2=f["P2G_minus_P1G_ms_SEMI_HELD_OUT"]-p2
    e3=f["P3p_minus_P1G_ms_HELD_OUT"]-p3p
    judged={
      "P2G_vs_P1G":{
         "sim_delta_ms":f["P2G_minus_P1G_ms_SEMI_HELD_OUT"],
         "physical_paired_median_delta_ms":p2,
         "signed_sim_minus_phys_ms":e2,"abs_error_ms":abs(e2),
         "allowed_error_ms":.1*abs(p2),
         "pass_10pct_delta":abs(e2)<=.1*abs(p2)},
      "P3p_vs_P1G":{
         "sim_delta_ms":f["P3p_minus_P1G_ms_HELD_OUT"],
         "physical_paired_median_delta_ms":p3p,
         "signed_sim_minus_phys_ms":e3,"abs_error_ms":abs(e3),
         "allowed_error_ms":.25,
         "pass_abs_0p25_ms":abs(e3)<=.25,
         "stricter_ten_percent_allowance_ms":.1*abs(p3p),
         "pass_stricter_10pct":abs(e3)<=.1*abs(p3p)},
      "P3_vs_P1G":{
         "label":"NO-LAYOUT-MODEL, report only, not judged",
         "sim_delta_ms":f["P3_minus_P1G_ms_NO_LAYOUT_MODEL"],
         "physical_paired_median_delta_ms":paired["P3"]["median_ms"]},
    }
    # RETRO, data from P3 p5_steady, never used in frozen C.
    base=calibrate("p5_sd8_hold_steady",capture_root=CROOT,sessions=P1)
    p2router=calibrate("p5_sd8_hold_steady",capture_root=CROOT,sessions=P2)
    router=router_calibration(base,p2router)
    p3q=calibrate("p5_steady",capture_root=CROOT,sessions=P3)
    p1q=calibrate("p5_steady",capture_root=CROOT,sessions=P1)
    def is_quant(x):return x.kind=="STAGE_END" and x.arg==2 and x.detail=="quant"
    quant_p3=[x.delay for x in p3q.program if is_quant(x)]
    quant_p1=[x.delay for x in p1q.program if is_quant(x)]
    if len(quant_p3)!=len(quant_p1)!=240 or len(quant_p3)!=240:
        raise RuntimeError("unexpected quant stage cardinality")
    if sum(1 for x in base.program if is_quant(x))!=len(quant_p3):
        raise RuntimeError("hold/steady quant stage occurrence mismatch")
    delays=iter(quant_p3)
    program=[replace(ins,delay=next(delays)) if is_quant(ins) else ins for ins in base.program]
    amended=replace(base,program=program)
    ext=RouterPlacement(router,"defer")
    model=TokenSim(amended,"hold",stage_check=False,extension=ext)
    retro=model.run()
    sim_no_layout=f["P3p_hold_ms"]
    physical_gap={
      k:median(t for s in v[:3] for t in s["measured_phys_boundary_gap_per_steady_token_ms"])
      for k,v in readings.items()
    }
    issues={int(msg.rsplit(":",1)[-1]):at for at,msg in retro.timeline if msg.startswith("pi:issue:")}
    retro_gap=[ms(issues[1240+10*t+2]-model.pi_completion_ticks[1240+10*t+1]) for t in (1,2)]
    retro_delta=retro.ms()-sim_no_layout
    phys_p3p=median(readings["P3"][i]["sim_independent_measured_phys_hold_ms"]
                   -readings["P3p"][i]["sim_independent_measured_phys_hold_ms"] for i in range(3))
    retro_result={
       "label":"RETRO, never used to freeze any P3 or P3p prediction",
       "quant_input_case":"P3 p5_steady only",
       "changed_CPU_operations":"240 STAGE_END(2,quant) per-static-instruction medians aligned by token and quant occurrence, not absolute hold-vs-steady instruction indices",
       "quant_extra_CPU_ms_per_token_from_P3_vs_P1_steady":ms(sum(a-b for a,b in zip(quant_p3,quant_p1))/4),
       "sim_P3_quant_only_hold_ms":retro.ms(),
       "sim_P3_quant_only_minus_P3p_ms":retro_delta,
       "physical_P3_minus_P3p_paired_median_ms":phys_p3p,
       "residual_signed_sim_minus_phys_ms":retro_delta-phys_p3p,
       "sim_quant_retro_pi_idle_gap_ms":retro_gap,
       "physical_pi_idle_gap_medians_ms":physical_gap,
       "sim_router_wait_chunks":sum(ext.wait_chunks.values()),
       "sim_router_forced_chunks":sum(ext.forced_chunks.values()),
       "reproduces_magnitude_within_0p25ms":abs(retro_delta-phys_p3p)<=.25,
       "explanation":"quant-stage CPU expansion is mostly hidden by PI; only ~4ms becomes exposed in simulated L1-to-L2 gap, vs ~5.6ms physical gap expansion. Model does not reproduce full P3-P3p 5.9ms effect.",
    }
    out={
      "evidence_label":"MEASURED-PHYS post-freeze C scoring + explicitly RETRO quant substitution",
      "frozen_commit":FREEZE_COMMIT,
      "frozen_commit_time":"2026-10-22T11:58:04-07:00",
      "frozen_sha256":sha(p),
      "capture_inputs":readings,"physical_hold_medians_ms":physical_medians,
      "physical_paired_deltas":paired,
      "sim_hold_absolute_errors":wall_error,
      "judged_primary":judged,
      "all_judged_hold_walls_pass_0p5pct":all(v["pass_0p5pct"] for k,v in wall_error.items() if k!="P3"),
      "retro":retro_result,
      "score_method":"strict-PASS raw CSV TOKEN_BEG 1->2 and 2->3 mean per capture; physical paired rounds r1-r3; P1G n5 median for hold",
      "source_note":"Original a2 physical results research note was stale (first physical session only) when accessed after freeze; captures are primary authority",
    }
    target=Path(__file__).parent/"results/heldout_c_a2_router_score.json"
    target.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    return out,target

if __name__=="__main__":
    scorecard,path=score()
    print(json.dumps({
      "output":str(path),
      "P2G":scorecard["judged_primary"]["P2G_vs_P1G"],
      "P3p":scorecard["judged_primary"]["P3p_vs_P1G"],
      "P3":scorecard["judged_primary"]["P3_vs_P1G"],
      "wall_gate":scorecard["sim_hold_absolute_errors"],
      "retro":scorecard["retro"],
    },sort_keys=True))

"""Capacity sensitivity SIM (not verified for unbuilt FFN widths).

Dense event model scales builder-exact layer bytes, RSP GEMVs by rows*cols,
and only FFN-specific CPU stage work by element count. The calibration labels
are deliberately distinct from emulator or physical results.
"""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
from collections import defaultdict
from statistics import median
import math

from .calibration import calibrate
from .freeze_shape import BROOT,BSESSIONS,AROOT,ASESSIONS,ms
from .freeze_pifast import PI_RATIO,scaled
from .shape_generator import generate
from .resim import TokenSim
from .router_extension import RouterPlacement,router_calibration

ROM_CAP=64*1024*1024-128*1024
USB_START=0x3800000
USB_END=USB_START+1024*1024
STRETCH=8357228
STRICT=7597480
HIDDEN=512
VOCAB=8192
BUILDER_F_FIXED=338432
PER_F_BYTES=774
FFN_RSP_FACTOR=1.03502    # one GEMV correction, ares profiler finding 2
CPU_FFV_WIDTH_HYPOTHESIS="scale only CPU act/quant FFN-specific stages linearly in width, not CPU norm/attention"
RESIDENT_BASE=7454880-3*(BUILDER_F_FIXED+PER_F_BYTES*1344)
# additional per physical layer and pass from builder extra_state_bytes
def extra_state(groups,loops):
    layers,steps=2*groups,2*groups*loops
    kv=(layers-6)*(2*2*128*64+2*2*2*128*4)
    model=(layers-6)*(7*24+2*512*4)+max(steps-12,0)*512*4
    return kv+model

def dense_layer_bytes(f):return BUILDER_F_FIXED+PER_F_BYTES*f

def dense_geometry(g,r,f):
    layer=dense_layer_bytes(f)
    rdram=RESIDENT_BASE+3*layer+(extra_state(g,r)-extra_state(5,2))
    # exact g5l2 build ROM includes build-specific metadata and fixed asset
    # prefix; other groups have 64-byte headers.
    rom=16564224+(2*g-10)*(dense_layer_bytes(f)+64)+10*PER_F_BYTES*(f-1344)
    total=(VOCAB*HIDDEN)+2*g*(4*HIDDEN*HIDDEN+3*HIDDEN*f)
    total+=HIDDEN*HIDDEN # real Engram K/V projection
    return {
      "layer_bytes":layer,"pi_stream_bytes_per_token":2*g*layer,
      "sdram_estimate_bytes":rom,
      "rdram_estimate_bytes":rdram,
      "params_estimate":total,
      "active_params_estimate":total,
      "rom_image_fit_estimate":rom<=ROM_CAP,
      "rdram_stretch_fit_estimate":rdram<=STRETCH,
      "rdram_strict_fit_estimate":rdram<=STRICT,
      "usb_debug_window_handling":"dense contiguous DFS may cross 0x3800000; MUST validate asset layout at build, no ROM read declared from estimate alone",
      "source":"script build_heldout_x5_v6.py layer_geometry/extra_state_bytes and aligned MAT_SHAPE rows, F1344 physical manifest anchor",
    }

def scale_dense_calibration(cal,g,r,f,rate):
    base=generate(cal,g,r)
    if f==1344 and rate==1: return base
    # Original source trace stage 'gemv' includes a mix of fixed Q/K/V,
    # 512x512 output, 3 FFN GEMVs, head. Only last 3 GEMVs in EACH
    # pass are FFN and scale F. No ares at F1600 or F1792; linearly
    # scale baseline waited RSP command median (F1344) by rows*cols ratio.
    program=[]
    byrsp={}
    within=[]
    stage=None
    for ins in base.program:
        if ins.kind=="PASS_BEG":within=[]
        if ins.kind=="STAGE_BEG":stage=ins.detail
        if ins.kind=="RSP_SUBMIT" and ins.arg>>12==0 and stage=="gemv":
            within.append(ins.arg)
            byrsp[ins.arg]=None
        if ins.kind=="STAGE_END":stage=None
        if ins.kind in ("PASS_END","TOKEN_END"):
            for ident in within[-3:]:byrsp[ident]="FFN_GEOMETRY_GEMV"
    rsp={}
    for ident,ticks in base.rsp_ticks.items():
        if byrsp.get(ident)=="FFN_GEOMETRY_GEMV":
            # The fixed GEMV correction is already embodied in console
            # observed F1344 median. For unbuilt widths the linear part is
            # identical to ares uncorrected rows*cols ratio with one GEMV
            # factor (1.03502) divided by the factor already calibrated.
            # Therefore do not multiply a second correction.
            rsp[ident]=round(ticks*f/1344)
        else:rsp[ident]=ticks
    active_stage=None
    for ins in base.program:
        if ins.kind=="STAGE_BEG":active_stage=ins.detail
        delay=ins.delay
        if f!=1344 and ins.category=="stage_cpu" and active_stage in (
             "act", "quant"):
            delay=round(delay*f/1344)
        program.append(replace(ins,delay=delay))
        if ins.kind=="STAGE_END":active_stage=None
    geo=dense_geometry(g,r,f)
    pi={k:round(v*geo["layer_bytes"]/dense_layer_bytes(1344)) for k,v in base.pi_ticks.items()}
    warm=round(base.initial_pi_residual_ticks*geo["layer_bytes"]/dense_layer_bytes(1344))
    return replace(base,program=program,rsp_ticks=rsp,pi_ticks=pi,
                   initial_pi_residual_ticks=warm)

def run_dense(g,r,f,rate,case, calibration=None, transform=None,
              apply_cpu_stage_residual_fit=False):
    if case not in ("p5_steady","p5_sd8_hold_steady"):
        raise ValueError(case)
    cal=calibration or calibrate(case,capture_root=BROOT,sessions=BSESSIONS)
    derived=scale_dense_calibration(cal,g,r,f,rate)
    if rate!=1.0:derived=scaled(derived,rate)
    if transform is not None:derived=transform(derived)  # opt-in what-if (vocab_whatif); None keeps every frozen path exact
    stage_fit=None
    if apply_cpu_stage_residual_fit:
        if (g,r)!=(5,2) or rate!=1.0 or case!="p5_steady" or transform is not None:
            raise ValueError("exclusive CPU-stage residual fit is only for g5l2 p5_steady at rate 1")
        from .stage_residual_fit import (
            apply_stage_residual_fit,
            predict_stage_residuals,
            training_nonstage_mean_ms,
        )
        program,stage_fit=apply_stage_residual_fit(derived.program,f)
        derived=replace(derived,program=program)
        stage_fit["training_nonstage_cpu_busy_residual_mean_ms"] = training_nonstage_mean_ms()
        stage_fit["projected_cpu_busy_residual_vs_unadjusted_tick_ms"]=(
            sum(predict_stage_residuals(f).values())+training_nonstage_mean_ms()
        )
    model=TokenSim(derived,"none" if case=="p5_steady" else "hold",
                   stage_check=False,groups=g,loops=r)
    prediction=model.run()
    a,b=prediction.token_starts[1],prediction.token_starts[3]
    span=2
    kind_ms={}
    for label in ("pi","rsp","sd","pi_fence","cpu"):
        busy=sum(max(0,min(t,b)-max(s,a))
                 for k,s,t,_ in prediction.operation_spans if k==label)/span
        kind_ms[label]=ms(busy)
    result = {
     "wall_ms":prediction.ms(),
     "PI_busy_ms":kind_ms["pi"],
     "PI_idle_ms":prediction.ms()-kind_ms["pi"],
     "RSP_busy_ms":kind_ms["rsp"],
     "fence_wait_ms":kind_ms["pi_fence"],
     "SD_cart_ms":kind_ms["sd"],
     "CPU_work_ms":kind_ms["cpu"],
     "binding_resource":max(("PI","RSP","CPU"),
                 key=lambda k:{"PI":kind_ms["pi"],"RSP":kind_ms["rsp"],"CPU":kind_ms["cpu"]}[k]),
     "duration_evidence":"SIM CPU geometry hypothesis + console RSP F1344 medians (ares GEMV factor 1.03502 validated for width classes, applied only once) + builder exact byte geometry"
    }
    if stage_fit is not None:
        result["cpu_stage_residual_fit"] = stage_fit
        result["duration_evidence"] += "; optional measured exclusive CPU-stage residual fit (g5l2 p5_steady only; separate non-stage CPU-busy residual retained)"
    return result

def regress_all_frozen():
    """Do not rewrite any immutable JSON. Read only calibration and frozen files."""
    from .freeze_shape import SHAPES,CASES
    from .freeze_pifast import run as pifast_run
    from .router_extension import router_calibration
    import json
    d=Path(__file__).parent/"frozen"
    base=calibrate("p5_steady",capture_root=BROOT,sessions=BSESSIONS)
    hold=calibrate("p5_sd8_hold_steady",capture_root=BROOT,sessions=BSESSIONS)
    def within(label,got,want):
        err=abs(got-want)/max(abs(want),1e-9)
        if err>0.001:raise AssertionError(f"{label}: {got} vs {want}, {err:.3%}")
        return err
    results={}
    for file in ("heldout_b_g5l2_sched_prediction.json","heldout_shape_g4l3_vs_g5l2_prediction.json",
                 "heldout_pifast_g5l2_prediction.json",
                 "heldout_a_stage_sched_prediction.json",
                 "heldout_c_a2_router_prediction.json"):
        if not (d/file).is_file():raise RuntimeError("missing freeze "+file)
    b=json.loads((d/"heldout_b_g5l2_sched_prediction.json").read_text())["frozen_prediction"]
    for case,policy,want in (("p5_steady","none",933.39824),
         ("p5_sd8_hold_steady","hold",b["hold_wall_ms_per_token"]),
         ("p5_sd8_hold_steady","sched",b["sched_wall_ms_per_token"])):
        c=base if policy=="none" else hold
        got=TokenSim(c,policy,stage_check=False).run().ms()
        results[f"B:{policy}"]=within(f"B:{policy}",got,want)
    shape=json.loads((d/"heldout_shape_g4l3_vs_g5l2_prediction.json").read_text())["forecast"]
    for (name,g,r) in (("g4l3",4,3),("g5l2",5,2)):
        for case,policy in CASES.items():
            c=base if policy=="none" else hold
            got=TokenSim(generate(c,g,r),policy,stage_check=False,groups=g,loops=r).run().ms()
            results[f"shape:{name}:{case}"]=within(f"shape:{name}:{case}",got,shape[name][case]["wall_ms_per_token"])
    fast=json.loads((d/"heldout_pifast_g5l2_prediction.json").read_text())
    for case in CASES:
        c=base if case=="p5_steady" else hold
        got=pifast_run(c,case,PI_RATIO)["wall_ms_per_token"]
        results[f"pifast:{case}"]=within(f"pifast:{case}",got,fast["forecast"][case]["fast"]["wall_ms_per_token"])
    a=json.loads((d/"heldout_a_stage_sched_prediction.json").read_text())["prediction"]
    from .calibration import CAP_ROOT,SESSIONS
    old=calibrate("p5_sd8_hold_steady",capture_root=CAP_ROOT,sessions=SESSIONS)
    results["A:hold"]=within("A:hold",TokenSim(old,"hold",stage_check=True).run().ms(),a["sim_p5_sd8_hold_steady_ms_per_token"])
    results["A:sched"]=within("A:sched",TokenSim(old,"sched",stage_check=True).run().ms(),a["sim_p5_sd8_sched_steady_ms_per_token"])
    # The C frozen P1G/P2G/P3p pipeline uses its own stand-in Engram calibration
    # and exactly the unchanged, measured-disjoint router source rules.
    from .freeze_c import CROOT,P1,P2,run as c_run
    f=json.loads((d/"heldout_c_a2_router_prediction.json").read_text())["prediction"]
    p1=calibrate("p5_sd8_hold_steady",capture_root=CROOT,sessions=P1)
    p2=calibrate("p5_sd8_hold_steady",capture_root=CROOT,sessions=P2)
    router=router_calibration(p1,p2)
    for kind,placement,expected in (
        ("P1G","baseline",f["P1G_hold_ms"]),
        ("P2G","block",f["P2G_hold_ms"]),
        ("P3p","defer",f["P3p_hold_ms"])):
        got,_=c_run(p1,placement,router)
        results[f"C:{kind}"]=within("C:"+kind,got.ms(),expected)
    # New density path equals plain B at 1344xg5l2 at both rate controls.
    for case in ("p5_steady","p5_sd8_hold_steady"):
        ours=run_dense(5,2,1344,1.,case)["wall_ms"]
        expected=shape["g5l2"][case]["wall_ms_per_token"]
        results[f"capacity:{case}"]=within("capacity:"+case,ours,expected)
    return results

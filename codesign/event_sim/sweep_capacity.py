"""First capacity what-if sweep, with BUILD SUPPORT separated from SIM estimates.

MoE rows are ANALYTIC-only (no real-Engram/top-2 source implementation);
intentionally no invented per-token timing. No console, no builds, no writes
outside the isolated worktree.
"""
from __future__ import annotations
import csv,json
from dataclasses import dataclass
from pathlib import Path
from .capacity import (dense_geometry,run_dense,ROM_CAP,USB_START,USB_END,
                       STRETCH,STRICT,PER_F_BYTES,BUILDER_F_FIXED,VOCAB,HIDDEN)
from .freeze_pifast import PI_RATIO

OUT=Path(__file__).resolve().parent/"results"
ROUTER_E_MAX=32
ROM_PREFIX_REAL=2761920

def moe_record_sizes(fs,fe,E):
    # Both FFN records use aligned 512xF and Fx512 INT4/scale tiling.
    common=BUILDER_F_FIXED+PER_F_BYTES*fs
    expert=PER_F_BYTES*fe
    return common,expert

def moe_layout(g,fs,fe,E):
    shared,exp=moe_record_sizes(fs,fe,E)
    at=ROM_PREFIX_REAL
    gaps=[]
    cannot_place=[]
    for group in range(g):
        at+=64 # packed group header
        for layer in range(2):
            before=at
            after=before+shared+E*exp
            if before<USB_END and after>USB_START:
                if layer==1:
                    gap=(USB_END-before+63)//64*64
                    at+=gap
                    gaps.append({"group":group,"layer":layer,"bytes":gap})
                else:
                    cannot_place.append({"group":group,"layer":layer,
                                         "reason":"first layer crosses USB; builder --moe-gap only supports layer 1"})
            at+=shared+E*exp
    # Aligned header/prefix and gap estimate, not byte-exact full build image.
    image=(at+63)//64*64
    # Real Engram adds 134,784 more prefix than stand-in A2.
    # RDRAM model anchored at stand-in P3p real dimensions; conservative
    # adjustment for the real-Engram fused buffer and ring size.
    selected=shared+exp
    rdram=7479392+134784+3*(selected-1378688)
    rdram+=(2*g-10)*(2*2*128*64+2*2*2*128*4+4096)
    return {"rom_estimate_bytes":image,"moe_cart_core_estimate_bytes":at-ROM_PREFIX_REAL,
        "rdram_estimate_bytes":rdram,"slot_estimate_bytes":selected,
        "usb_gap_candidates":gaps,"usb_unplaceable_layers":cannot_place,
        "fits_rom_and_save_estimate":image<=ROM_CAP,
        "fits_debug_window_estimate":len(cannot_place)==0,
        "fits_rdram_stretch_estimate":rdram<=STRETCH,
        "fits_rdram_strict_estimate":rdram<=STRICT,
        "size_evidence":"ANALYTIC, x5v6_moe.py pack_expert/make_group, real-Engram F1344 source manifest offset and P3p physical build geometry anchor"}

def moe_params(g,fs,fe,E,k):
    layers=2*g
    fixed=VOCAB*HIDDEN+HIDDEN*HIDDEN+layers*4*HIDDEN*HIDDEN
    shared=layers*3*HIDDEN*fs
    expert=layers*3*HIDDEN*fe
    routing=layers*E*HIDDEN # A2 FP32 router weights
    return {"total":fixed+shared+E*expert+routing,
            "active":fixed+shared+k*expert+routing,
            "definition":"ANALYTIC count, 512 hidden, 8192 vocab, 4 projections per layer, 3 FFN matrices and 512xE router per layer; excludes small biases/norm/scales"}

def dense_rows():
    rows=[]
    for g in (4,5,6):
        for f in (1344,1600,1792):
            geom=dense_geometry(g,2,f)
            for rate in (1.,PI_RATIO):
                p=run_dense(g,2,f,rate,"p5_steady")
                h=run_dense(g,2,f,rate,"p5_sd8_hold_steady")
                # Explicitly empirical/hypothesis uncertainty: additional
                # ±3% wall for width != calibrated, +2% for unvalidated G6,
                # +0.213ms measured within-calibration residual.
                frac=(.03 if f!=1344 else 0.)+(.02 if g==6 else 0.)
                err=0.213259+frac*h["wall_ms"]
                feasible=geom["rom_image_fit_estimate"] and geom["rdram_stretch_fit_estimate"]
                binding=("PI" if h["fence_wait_ms"]>0.01 else
                    "RSP" if h["RSP_busy_ms"]>=h["CPU_work_ms"] else "CPU")
                flag=("none" if g in (4,5) and f==1344 else
                      "requires builder extension: --ffn F and/or --builds g6l2")
                rows.append({
                    "type":"dense","G":g,"R":2,"F":f,"E":0,"top_k":0,
                    "Fs":"","Fe":"","PI_rate":round(rate,8),"Engram":"real_sd8_hold",
                    "total_params":geom["params_estimate"],
                    "active_params_per_token":geom["active_params_estimate"],
                    "SDRAM_bytes_estimate":geom["sdram_estimate_bytes"],
                    "RDRAM_high_water_estimate_bytes":geom["rdram_estimate_bytes"],
                    "RDRAM_strict_pass_estimate":geom["rdram_strict_fit_estimate"],
                    "RDRAM_stretch_pass_estimate":geom["rdram_stretch_fit_estimate"],
                    "ROM_save_pass_estimate":geom["rom_image_fit_estimate"],
                    "USB_debug_pass_estimate":"not individually audited; build mandatory",
                    "p5_SIM_ms_token":round(p["wall_ms"],6),
                    "hold_SIM_ms_token":round(h["wall_ms"],6),
                    "PI_busy_SIM_ms_token":round(h["PI_busy_ms"],6),
                    "PI_idle_SIM_ms_token":round(h["PI_idle_ms"],6),
                    "fence_wait_SIM_ms_token":round(h["fence_wait_ms"],6),
                    "RSP_busy_SIM_ms_token":round(h["RSP_busy_ms"],6),
                    "CPU_work_SIM_ms_token":round(h["CPU_work_ms"],6),
                    "binding_resource_SIM":binding,
                    "uncertainty_low_hold_ms":round(h["wall_ms"]-err,6),
                    "uncertainty_high_hold_ms":round(h["wall_ms"]+err,6),
                    "band_source":"HYPOTHESIS +/-3% width extrapolation +2% G6 plus 0.213259ms observed within-sample residual; not calibrated CI",
                    "within_667_to_1000_hold":667<=h["wall_ms"]<=1000,
                    "build_supported_today":flag=="none",
                    "build_flags_status":flag,
                    "sweep_status":"SIM counterfactual, unbuilt",
                    "point_Evidence":"MEASURED-PHYS F1344 g5l2 calibration + HYPOTHESIS scaling via builder INT4 geometry and ares single 1.035 GEMV factor",
                    "usable_for_Pareto":feasible,
                })
    return rows

def moe_rows():
    rows=[]
    for fs in (704,):
        for fe in (640,768,896):
            for e in range(4,ROUTER_E_MAX+1):
                for k in (1,2):
                    if e<k:continue
                    m=moe_layout(5,fs,fe,e)
                    if not (m["fits_rom_and_save_estimate"] and m["fits_debug_window_estimate"]):
                        continue
                    params=moe_params(5,fs,fe,e,k)
                    for rate in (1.,PI_RATIO):
                        rows.append({
                          "type":"MoE","G":5,"R":2,"F":"","Fs":fs,"Fe":fe,"E":e,"top_k":k,
                          "PI_rate":round(rate,8),"Engram":"real_sd8_hold",
                          "total_params":params["total"],"active_params_per_token":params["active"],
                          "SDRAM_bytes_estimate":m["rom_estimate_bytes"],
                          "RDRAM_high_water_estimate_bytes":m["rdram_estimate_bytes"],
                          "RDRAM_strict_pass_estimate":m["fits_rdram_strict_estimate"],
                          "RDRAM_stretch_pass_estimate":m["fits_rdram_stretch_estimate"],
                          "ROM_save_pass_estimate":m["fits_rom_and_save_estimate"],
                          "USB_debug_pass_estimate":"ANALYTIC gap placement only; actual asset windows require build verifier",
                          "p5_SIM_ms_token":"","hold_SIM_ms_token":"",
                          "PI_busy_SIM_ms_token":"","PI_idle_SIM_ms_token":"",
                          "fence_wait_SIM_ms_token":"","RSP_busy_SIM_ms_token":"",
                          "CPU_work_SIM_ms_token":"","binding_resource_SIM":"unmodeled",
                          "uncertainty_low_hold_ms":"","uncertainty_high_hold_ms":"",
                          "band_source":"no credible ROM/runtime-backed event model for E!=10, top-2, or real Engram plus MoE",
                          "within_667_to_1000_hold":"unassessed",
                          "build_supported_today":False,
                          "build_flags_status":"BLOCKED: real Engram MoE prohibited; A2 source E=10 Fs704 Fe640 only; top-2, variable E/Fe need code",
                          "sweep_status":"ANALYTIC capacity feasibility ONLY; timing withheld, not a SIM prediction",
                          "point_Evidence":"x5v6_moe.py expert records + P3p manifest footprint; ROM gap estimate, never built",
                          "usable_for_Pareto":False,
                        })
    return rows

def main():
    rows=dense_rows()+moe_rows()
    OUT.mkdir(exist_ok=True)
    path=OUT/"capacity_pareto_first_sweep_v1.csv"
    fields=list(rows[0].keys())
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fields,lineterminator="\n");w.writeheader();w.writerows(rows)
    usable=[x for x in rows if x["usable_for_Pareto"] and x["within_667_to_1000_hold"] is True]
    fast=[x for x in rows if x["type"]=="dense" and x["PI_rate"]!=1.]
    summary={
       "artifact_kind":"Tensor64 first capacity what-if sweep, not frozen ROM predictions",
       "dense_rows":len([x for x in rows if x["type"]=="dense"]),
       "moe_analytic_only_rows":len([x for x in rows if x["type"]=="MoE"]),
       "dense_feasible_hold_target_rows":len(usable),
       "fast_PI_bound_count":sum(x["binding_resource_SIM"]=="PI" for x in fast),
       "fast_any_PI_fence_wait_count":sum(x["fence_wait_SIM_ms_token"]>0.01 for x in fast),
       "major_blocker":"No PI-bound row at PI=0.76111 in the requested G4-6,R2,F1344/1600/1792 grid. Cannot freeze one compute and one PI bound without expanding shapes, loops or width. MoE real Engram/top-2 and variable widths are not buildable with existing builder/runtime. Do not pretend --moe-* flags work.",
       "calibration":"g5l2 real F1344 strict-PASS B baseline/hold, no PI-fast captures read",
       "near_target_fast_dense":[{"G":x["G"],"F":x["F"],"hold_ms":x["hold_SIM_ms_token"],"PI_busy_ms":x["PI_busy_SIM_ms_token"],
           "PI_idle_ms":x["PI_idle_SIM_ms_token"],"rdram_stretch":x["RDRAM_stretch_pass_estimate"]}
          for x in fast if x["within_667_to_1000_hold"] is True],
    }
    dest=OUT/"capacity_pareto_first_sweep_v1_summary.json"
    dest.write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()

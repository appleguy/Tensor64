"""Isolated, deterministic, read-only proposal front door for Tensor64 panelists.

Only --out receives application writes. Calibrations and historical freezes are
opened read-only and SHA-256 verified against the immutable frozen manifest.
Never read currently running fv2/cv2/fv3 physical captures.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

from .calibration import calibrate
from .calibration_inputs import calibration_csv
from .capacity import (ROM_CAP, USB_START, USB_END, STRICT, STRETCH,
                       dense_geometry, scale_dense_calibration)
from .freeze_shape import BROOT, BSESSIONS, AROOT, ASESSIONS, ms
from .freeze_c import CROOT, P1, P2
from .freeze_pifast import scaled
from .resim import TokenSim
from .router_extension import RouterPlacement, router_calibration
from .sweep_capacity import moe_layout, moe_params
from .engram_capacity import (layout as engram_layout, validate_shape as validate_engram,
    DEFAULT_ROWS, DEFAULT_ORDERS, DEFAULT_HEADS, DEFAULT_DHEAD, DEFAULT_BITS, SD_CAP)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FROZEN = HERE / "frozen"
FIELDS = ("groups", "layers_per_group", "loops", "ffn", "moe_shared",
          "ffn_state_gap_after_gate_bytes",
          "experts", "expert_ffn", "top_k", "engram_reads", "sd_policy",
          "pi", "engram_implementation", "router_placement",
          "engram_rows", "engram_orders", "engram_heads", "engram_dhead", "engram_bits", "engram_layout")
DEFAULTS = dict(groups=5, layers_per_group=2, loops=2, ffn=1344,
                ffn_state_gap_after_gate_bytes=0,
                moe_shared=None, experts=None, expert_ffn=None, top_k=None,
                engram_reads=8, sd_policy="hold", pi="ctrl",
                engram_implementation="real", router_placement="defer",
                engram_rows=DEFAULT_ROWS,engram_orders=DEFAULT_ORDERS,
                engram_heads=DEFAULT_HEADS,engram_dhead=DEFAULT_DHEAD,engram_bits=DEFAULT_BITS,
                engram_layout="slot128")
PIFAST = "heldout_pifast_v2_g5l2_prediction.json"
SHAPE = "heldout_shape_g4l3_vs_g5l2_prediction.json"
A2 = "heldout_c_a2_router_prediction.json"
LABELS = ("HELD-OUT-VALIDATED", "EXTRAPOLATED", "ANALYTIC-ONLY", "REFUSED")
MEASURES = ("wall_ms_per_token", "band_low_ms", "band_high_ms", "tokens_per_second",
            "PI_busy_ms", "PI_idle_ms", "CPU_busy_ms", "RSP_busy_ms", "SD_busy_ms",
            "PI_fence_wait_ms", "RSP_exposed_wait_ms", "SD_PI_wait_ms")


def number(value, label, why):
    if label not in LABELS:
        raise ValueError(label)
    return {"value": value, "evidence": label, "source_or_reason": why}


def frozen(name):
    data = FROZEN / name
    hashes = dict(reversed(line.split(maxsplit=1)) for line in
                  (FROZEN / "SHA256SUMS").read_text().splitlines())
    if name not in hashes or hashlib.sha256(data.read_bytes()).hexdigest() != hashes[name]:
        raise ValueError("frozen artifact hash mismatch: " + name)
    return json.loads(data.read_text())


class VerifiedInputs:
    """In-process cache only, never written to the worktree."""
    def __init__(self):
        self.shape = frozen(SHAPE)
        self.c = frozen(A2)
        self.v2 = frozen(PIFAST)
        self.cache = {}
        self.authorized = {
            **self.shape["allowed_calibration"]["trace_sha256"],
            **self.c["allowlisted_inputs_only"]["input_sha256"],
        }
        self.checked = set()
        self.registry = load_registry()
    def get(self, case, pool="B"):
        if case not in ("p5_steady", "p5_sd8_hold_steady"):
            raise ValueError("only steady/hold calibration may be used")
        root,sessions = {"B": (BROOT,BSESSIONS), "A": (AROOT,ASESSIONS),
                         "P1": (CROOT,P1), "P2": (CROOT,P2)}[pool]
        paths = [root / session / "trace" / (case + ".csv") for session in sessions]
        for path in paths:
            key = str(path)
            if key not in self.authorized:
                raise ValueError("unregistered calibration file: " + key)
            if key not in self.checked:
                if hashlib.sha256(calibration_csv(path).read_bytes()).hexdigest() != self.authorized[key]:
                    raise ValueError("calibration SHA256 changed: " + key)
                self.checked.add(key)
        k=(pool,case)
        if k not in self.cache:
            self.cache[k]=calibrate(case, capture_root=root, sessions=sessions)
        return self.cache[k]


def load_registry():
    path=HERE/"heldout_registry.json"
    data=json.loads(path.read_text())
    for ent in data["entries"]:
        if ent["status"] not in ("PASS","FAIL","PENDING"):
            raise ValueError("invalid held-out registry status: "+str(ent["status"]))
        # SHA against bundled immutable freezes; external main freezes are
        # explicitly optional for git-archive exports.
        f=ent["freeze"]
        if "/" not in f:
            sha=hashlib.sha256((FROZEN/f).read_bytes()).hexdigest()
            if sha!=ent["sha256"]:raise ValueError("registry freeze SHA mismatch "+f)
    return data


def matching_registry_entry(c,case,moe,inputs):
    """Exact case/domain match: an unrelated PASS never validates a proposal."""
    candidates=[]
    for ent in inputs.registry["entries"]:
        dom=ent["domain"]
        if (dom["kind"]=="moe")!=moe or case not in ent["cases"]:continue
        if any(c.get(k)!=v for k,v in dom.items() if k!="kind"):continue
        if c["router_placement"]!="defer" and ent["id"]=="a2_pifast_v1":
            continue
        candidates.append(ent)
    return max(candidates,key=lambda z:len(z["domain"])) if candidates else None


def registry_evidence(c,case,moe,inputs):
    """Unreplicated or mixed evidence cannot promote an entire A2 domain."""
    ent=matching_registry_entry(c,case,moe,inputs)
    if ent is None:return None
    per_case=ent.get("case_verdicts",{}).get(case)
    if per_case:
        qualifier=f"case {per_case['status']} n={per_case['n']}" + (" PROVISIONAL" if per_case.get("provisional") else "")
        # Case PASS n2 does not override a whole-family FAIL or count as
        # independently replicated validation; retain its own verdict.
        validated=(ent["status"]=="PASS" and per_case["status"]=="PASS"
                   and not per_case.get("provisional"))
        label="HELD-OUT-VALIDATED" if validated else "EXTRAPOLATED"
        return label,(f"held-out {ent['id']} {qualifier}; whole family {ent['status']}; "
                      f"paired err {per_case['delta_error_ms']:+.6f} ms "
                      f"({abs(per_case['delta_error_frac']):.2%} of measured delta); "
                      f"score {ent['score_path']}. {ent['score_note']}")
    if ent["status"]=="PASS":
        return "HELD-OUT-VALIDATED",f"held-out {ent['id']} PASS: {ent['score_path']} ({ent['score_note']})"
    if ent["status"]=="FAIL":
        return "EXTRAPOLATED",f"held-out {ent['id']} FAIL: {ent['score_path']} ({ent['score_note']}); invalidated in-domain forecast"
    return "EXTRAPOLATED",f"held-out {ent['id']} PENDING: {ent['score_note']}"


def policy_case(policy):
    return ("p5_steady" if policy == "none" else
            "p5_sd8_hold_steady" if policy=="hold" else "p5_sd8_sched_steady")


def valid_config(raw):
    c = dict(DEFAULTS)
    c.update({k:v for k,v in raw.items() if k in FIELDS and v not in ("",None)})
    c["stage_check"]=bool(raw.get("stage_check",False))
    for k in ("engram_rows","engram_orders"):
        if isinstance(c[k],str):
            try:c[k]=tuple(int(x.strip()) for x in c[k].split(","))
            except ValueError:c[k]=()
        else:c[k]=tuple(c[k])
    errors=[]
    for key in ("groups","layers_per_group","loops","ffn","moe_shared",
                "ffn_state_gap_after_gate_bytes","experts","expert_ffn","top_k","engram_reads",
                "engram_heads","engram_dhead","engram_bits"):
        if c.get(key) is not None:
            try:c[key]=int(c[key])
            except (ValueError,TypeError): errors.append(key+" requires an integer")
    for key in ("groups","layers_per_group","loops","ffn"):
        if isinstance(c.get(key),int) and c[key]<=0:errors.append(key+" must be positive")
    gap = c.get("ffn_state_gap_after_gate_bytes")
    if isinstance(gap, int) and (gap < 0 or gap > 65_536 or gap % 64):
        errors.append("ffn_state_gap_after_gate_bytes must be a multiple of 64 in 0..65536")
    moe = any(c.get(k) is not None for k in
              ("moe_shared","experts","expert_ffn","top_k"))
    if moe and not all(c.get(k) is not None for k in
                       ("moe_shared","experts","expert_ffn","top_k")):
        errors.append("MoE requires all --moe-shared --experts --expert-ffn --top-k")
    if moe and c["ffn"]!=1344:
        errors.append("current Tick MoE capacity model uses --moe-shared/--expert-ffn, not --ffn; keep default F1344 placeholder or extend the analytical model")
    if moe and c["ffn_state_gap_after_gate_bytes"]:
        errors.append("FFN state gap layout profile is supported only for dense FFN")
    for width in ("ffn","moe_shared","expert_ffn"):
        if isinstance(c.get(width),int) and c[width]%64:
            errors.append(width+" must be a multiple of 64 in current Tick INT4 builder/RSP tiling; smaller tails need an implementation change, not prohibited N64 hardware")
    if not errors:errors.extend(validate_engram(c))
    if c["engram_reads"] not in (0,8):
        errors.append("engram_reads must be 0 or 8")
    if c["sd_policy"] not in ("hold","sched"):
        errors.append("sd_policy must be hold or sched")
    if c["pi"] not in ("ctrl","fast"):
        errors.append("pi must be ctrl or fast")
    if c["router_placement"] not in ("defer","none","block","current"):
        errors.append("router placement must be defer|none|block|current")
    if c["router_placement"]=="current":
        errors.append("current-hidden-state routing unsupported by current Tick/A2 one-load-ahead interface; a different schedule requires implementation and measurement")
    if c["engram_implementation"] not in ("standin","real"):
        errors.append("engram_implementation must be real or standin")
    if isinstance(c["top_k"],int) and isinstance(c["experts"],int):
        if c["top_k"]<1 or c["top_k"]>c["experts"]:
            errors.append("top_k must be between 1 and experts")
    if c["layers_per_group"]!=2:
        errors.append("current Tick source generator covers exactly two layers per group; other layer counts need program-generation code")
    if not 1<=c["groups"]<=6 or not 1<=c["loops"]<=4:
        errors.append("current Tick operation generator supports G=1..6 and R=1..4, not a fundamental N64 hardware bound")
    if c["stage_check"] and (c["groups"],c["loops"],c["ffn"],c["pi"])!=(5,2,1344,"ctrl"):
        errors.append("stage-check A replay supported only for G5 R2 F1344 ctrl PI")
    if not moe and c["router_placement"]!="defer":
        errors.append("router placement only applies to MoE")
    return c,moe,errors


def metrics_from_run(p, model):
    begin,end=p.token_starts[1],p.token_starts[3]
    def duration(kind):
        return sum(max(0,min(stop,end)-max(start,begin))
                   for k,start,stop,_ in p.operation_spans if k==kind)/2/46875
    busy=duration("pi")
    cpu=duration("cpu")
    return {
      "wall_ms_per_token":p.ms(),
      "PI_busy_ms":busy, "PI_idle_ms":p.ms()-busy,
      "CPU_busy_ms":cpu,"RSP_busy_ms":duration("rsp"),"SD_busy_ms":duration("sd"),
      "PI_fence_wait_ms":duration("pi_fence"),
      "RSP_exposed_wait_ms":duration("rsp_wait"),
      "SD_PI_wait_ms":duration("sd_pi_wait"),
    }


def dense_cases(config, inputs):
    g,r,f=config["groups"],config["loops"],config["ffn"]
    pi=config["pi"]
    rate=1. if pi=="ctrl" else inputs.v2["PI_ratio_source"]["empirical_fast_to_ctrl"]
    stage=config.get("stage_check",False)
    results={}
    all_cases=["p5_steady"]
    if config["engram_reads"]==8:
        all_cases += ["p5_sd8_hold_steady","p5_sd8_sched_steady"]
    for case in all_cases:
        mode = "none" if case=="p5_steady" else ("hold" if "hold" in case else "sched")
        pool = "A" if stage else "B"
        cal = inputs.get("p5_steady" if mode=="none" else "p5_sd8_hold_steady",pool)
        from .shape_generator import generate
        based=scale_dense_calibration(cal,g,r,f,1.)
        if pi=="fast":based=scaled(based,rate)
        model=TokenSim(based,mode,stage_check=bool(stage),groups=g,loops=r)
        p=model.run()
        results[case]=metrics_from_run(p,model)
    return results


def moe_cases(config,inputs):
    # Only the built A2 C P1G/P2G/P3p stand-in g5l2 E10 Fs704 Fe640
    # top-1 ctrl policy has event timing. Real Engram+MoE was never built.
    if not (config["groups"],config["loops"],config["layers_per_group"])==(5,2,2):
        return {}, "MoE execution outside held-out C geometry"
    if not (config["moe_shared"],config["experts"],config["expert_ffn"],
            config["top_k"])==(704,10,640,1):
        return {}, "variable expert width/count/top-k unmodeled; C supports only Fs704,E10,Fe640,top1"
    if config["engram_implementation"]!="standin" or config["engram_reads"]!=8:
        return {}, "real Engram+MoE combined runtime unavailable; C validates stand-in Engram SD8 only"
    if config["pi"]=="fast" and config["router_placement"]!="defer":
        return {}, "A2 fast PI freeze covers deferred router only"
    if config["sd_policy"]!="hold":
        return {}, "MoE A2 C and A2-fast only calibrated for hold SD policy"
    rate=(1. if config["pi"]=="ctrl" else
          inputs.v2["PI_ratio_source"]["empirical_fast_to_ctrl"])
    timings={}
    for case,mode in (("p5_steady","none"),("p5_sd8_hold_steady","hold")):
        c=inputs.get(case,"P1")
        p2=inputs.get(case,"P2")
        router=router_calibration(c,p2)
        ext=RouterPlacement(router,config["router_placement"]) if config["router_placement"]!="none" else None
        cal=scaled(c,rate) if rate!=1. else c
        m=TokenSim(cal,mode,stage_check=False,extension=ext)
        p=m.run()
        timings[case]=metrics_from_run(p,m)
    return timings,None


def expected_evidence(config,case,moe,unmodeled,inputs=None):
    if unmodeled:
        return "ANALYTIC-ONLY",unmodeled
    if inputs is not None:
        found=registry_evidence(config,case,moe,inputs)
        if found:return found
    g,r,f=config["groups"],config["loops"],config["ffn"]
    if moe:
        return "EXTRAPOLATED", "MoE timing not in a PASS held-out registry domain (C permits hold only, A2-fast pending)"
    if config.get("stage_check",False):
        return "EXTRAPOLATED", "stage-check A data may be validated only by exact PASS registry match"
    exact=g==5 and r==2 and f==1344
    shape=g==4 and r==3 and f==1344
    if exact and config["pi"]=="ctrl":
        return "EXTRAPOLATED","CDB3 near B, but case/config not in PASS registry domain"
    if shape and config["pi"]=="ctrl":
        return "EXTRAPOLATED","g4l3 near shape validation, but case/config not in PASS registry domain"
    if exact and config["pi"]=="fast":
        return "EXTRAPOLATED","fast PI outside an exact matching real-Engram PASS registry domain; no inherited physical validation"
    dimensions=[]
    if g not in (4,5): dimensions.append("groups "+str(g))
    if r!=2: dimensions.append("loop depth "+str(r))
    if f!=1344: dimensions.append("FFN width "+str(f)+" (rows×cols CPU/RSP timing hypothesis)")
    if config["pi"]=="fast":dimensions.append("fast PI outside g5l2 validation")
    if config["engram_reads"]==0:dimensions.append("Engram SD disabled, no matched Engram-off held-out")
    if not dimensions:dimensions=["unbuilt group/loop configuration"]
    return "EXTRAPOLATED",", ".join(dimensions)


def envelope(config,moe):
    g,r=config["groups"],config["loops"]
    if moe:
        sizes=moe_layout(g,config["moe_shared"],config["expert_ffn"],config["experts"])
        params=moe_params(g,config["moe_shared"],config["expert_ffn"],
                          config["experts"],config["top_k"])
        standin_anchor=7924104-moe_layout(5,704,640,10)["rdram_estimate_bytes"]
        rdram=sizes["rdram_estimate_bytes"]+standin_anchor
        if config["engram_implementation"]=="real" and config["engram_reads"]==8:
            rdram+=185*1024
        return {"cart_bytes":sizes["rom_estimate_bytes"],
            "rdram_high_water_bytes":rdram,
            "unique_params":params["total"],"active_params":params["active"],
            "usb_safety":len(sizes["usb_unplaceable_layers"])==0,
            "usb_reason":("expert record estimated gap for layer 1 only; actual ROM verify required"
                if len(sizes["usb_unplaceable_layers"])==0 else str(sizes["usb_unplaceable_layers"])),
            "rdram_complete":config["top_k"]==1,
            "model":"ANALYTIC-ONLY source x5v6_moe.py; measured A2 7,924,104 B stand-in top1 memory anchor; real adds hypothetical 185 KiB; top-k>1 high-water is a LOWER BOUND only, additional expert buffers/schedule unmodeled"}
    geo=dense_geometry(g,r,config["ffn"])
    rom=geo["sdram_estimate_bytes"]
    usb=rom<=USB_START
    return {"cart_bytes":rom,"rdram_high_water_bytes":geo["rdram_estimate_bytes"],
            "unique_params":geo["params_estimate"],"active_params":geo["active_params_estimate"],
            "usb_safety":usb,
            "usb_reason":("dense contiguous DFS below USB window" if usb else
                          "dense contiguous image crosses ROM offset 0x3800000; no proven gap"),
            "rdram_complete":True,
            "model":"ANALYTIC-ONLY builder dense layer geometry; actual ROM validation required; G6 uses unbuilt generic middle group plus final-group template"}


def predict_one(user,index,inputs):
    c,moe,problems=valid_config(user)
    result={"index":index,"configuration":c,"cases":{},"issues":problems,
            "binding_resource":None,"constraints":{}}
    if not problems:
        geo=envelope(c,moe)
        if geo["cart_bytes"]>ROM_CAP: problems.append("cart bytes exceed current 64 MiB image minus 128 KiB reserved save capacity")
        if geo["rdram_high_water_bytes"]>STRETCH: problems.append("estimated RDRAM high-water above current 8,357,228 B stretch-runtime tier, not an immutable N64 memory limit")
        if not geo["usb_safety"]: problems.append("current image placement overlaps the reserved ROM USB debug window; alternative gap layout needs a build verifier; "+geo["usb_reason"])
        table=engram_layout(c)
        if table["SD_required_bytes"]>SD_CAP:
            problems.append("Engram SD tables plus reserved prefix exceed 512 MB budget")
        # Layout changes alone (row count) preserve valid timing. If heads/
        # orders/dhead/bits changed, no measured CPU/SD schedule can be reused.

        analytic="ANALYTIC-ONLY"
        source=geo["model"]
        result["constraints"]={
          "cart_bytes":number(geo["cart_bytes"],analytic,source),
          "cart_limit_bytes":number(ROM_CAP,analytic,"ROM 64 MiB minus 128 KiB save"),
          "RDRAM_high_water_bytes":number(geo["rdram_high_water_bytes"],analytic,source),
          "RDRAM_strict_bytes":number(STRICT,analytic,"strict N64 tier"),
          "RDRAM_stretch_bytes":number(STRETCH,analytic,"stretch N64 tier"),
          "RDRAM_estimate_kind":"high_water_estimate" if geo["rdram_complete"] else "lower_bound_top1_slots_only",
          "RDRAM_strict_pass":(geo["rdram_high_water_bytes"]<=STRICT if geo["rdram_complete"] else None),
          "RDRAM_stretch_pass":(geo["rdram_high_water_bytes"]<=STRETCH if geo["rdram_complete"] else None),
          "USB_debug_window_safe_estimate":geo["usb_safety"],
          "USB_debug_window_reason":geo["usb_reason"],
          "SD_table_image_bytes":number(table["table_image_bytes"],analytic,table["layout_source"]),
          "SD_prefix_reserve_bytes":number(table["prefix_reserve_bytes"],analytic,"SD card reserved first 8192 LBAs (4 MiB)"),
          "SD_required_bytes":number(table["SD_required_bytes"],analytic,table["layout_source"]),
          "SD_bytes_read_per_token":number(table["SD_bytes_read_per_token"],analytic,"one 512B sector per Engram lookup"),
          "SD_limit_bytes":number(SD_CAP,analytic,"512 MiB card"),
          "engram_parameters":number(table["engram_parameters"],analytic,"sum(rows per order × heads × dhead)"),
          "trunk_unique_parameters":number(geo["unique_params"],analytic,source),
          "trunk_active_parameters":number(geo["active_params"],analytic,source),
          "unique_parameters":number(geo["unique_params"]+table["engram_parameters"],analytic,source+" + Engram rows"),
          "active_parameters_per_token":number(geo["active_params"]+table["SD_reads_per_token"]*table["dhead"],analytic,"trunk active + fetched Engram vectors"),
        }
        if not moe:
            from .cache_sim import simulate_ffn_alignment_sweep
            result["ffn_cache_simulation"]={
              "profile":simulate_ffn_alignment_sweep(c["ffn"],c["ffn_state_gap_after_gate_bytes"]),
              "timing_model_use":"diagnostic only; cache event counts do not change Tick CPU or wall-time predictions",
              "evidence":"SIM static VR4300 D-cache address simulation; raw-buffer alignment swept at 16-byte phases",
              "instruction_cache":{
                "status":"not simulated by Tick",
                "reason":"Tick has no compiled ELF or dynamic PC/hot-line sequence input; the existing ELF audit reports static function footprints, not per-stage instruction refills",
                "evidence":"separate MEASURED-PHYS code-layout probes establish that I-cache placement can move stage time; those values are not transferable to this ROM shape",
              },
            }
    if problems:
        result["status"]="REFUSED"
        result["issues"]=problems
        # The estimate remains present and traceable, but a breached
        # hardware bound is explicitly labelled REFUSED for each metric.
        limits=(("cart_bytes",ROM_CAP,"ROM/save"),
                ("RDRAM_high_water_bytes",STRETCH,"RDRAM stretch"),
                ("SD_required_bytes",SD_CAP,"SD capacity"))
        for field,limit,kind in limits:
            metric=result["constraints"].get(field)
            if metric is not None and metric["value"]>limit:
                metric["evidence"]="REFUSED"
                metric["source_or_reason"]+=("; exceeds "+kind+" of the current measured/build target, not a universal hardware maximum")
        return result
    all_cases=("p5_steady","p5_sd8_hold_steady","p5_sd8_sched_steady") if c["engram_reads"]==8 else ("p5_steady",)
    if not moe and c["engram_implementation"]!="real" and c["engram_reads"]:
        timings={}
        unmodeled="dense stand-in SD8 has no source/calibration-matched event program; B, shape and fast held-outs require real Engram"
    elif not table["timing_class_unchanged_by_rows_only"] and c["engram_reads"]:
        timings={}
        unmodeled="Engram order/head/dhead/bit configuration changes compute/lookup layout; event timing unavailable"
    elif moe:
        timings,unmodeled=moe_cases(c,inputs)
    else:
        unmodeled=None
        timings=dense_cases(c,inputs)
    data=inputs.shape["uncertainty"]["bands_ms_per_token"]
    fastbands=inputs.v2["bands"]
    selected=("p5_sd8_"+c["sd_policy"]+"_steady" if c["engram_reads"]==8
              else "p5_steady")
    for case in all_cases:
        label,source=expected_evidence(c,case,moe,unmodeled,inputs)
        if (c["engram_rows"]!=DEFAULT_ROWS or c["engram_layout"]!="slot128") and not unmodeled:
            source+="; capacity ANALYTIC-ONLY: Engram rows/layout changed but eight 512B reads/token unchanged; packed15 unaligned CPU row extract cost not physically measured (small arithmetic, no added SIM constant)"
        if c["engram_layout"]=="packed15" and not unmodeled:
            label="EXTRAPOLATED"
            source+="; packed15 SD row extraction not MEASURED-PHYS (SIM time inherited unchanged)"
        t=timings.get(case)
        if t is None:
            reason=source if unmodeled else "no MoE A2 p5 or sched timing calibration for this case; hold-only event model"
            result["cases"][case]={k:number(None,"ANALYTIC-ONLY",reason) for k in MEASURES}
            continue
        wall=t["wall_ms_per_token"]
        if not moe and (c["groups"],c["loops"],c["ffn"]) in ((4,3,1344),(5,2,1344)) and c["pi"]=="ctrl" and not c.get("stage_check",False):
            ident="g4l3_ms" if c["groups"]==4 else "g5l2_ms"
            low,high=data[case][ident]
            bandwhy="frozen held-out SHAPE session sensitivity (descriptive, not CI)"
        elif not moe and (c["groups"],c["loops"],c["ffn"])==(5,2,1344) and c["pi"]=="fast":
            low,high=fastbands[case]["fast_wall_ms_per_token"]
            bandwhy="frozen v2 fast PI empirical/sweep sensitivity (not CI)"
        elif moe and c["pi"]=="fast":
            low,high=wall-.213259-.01*wall,wall+.213259+.01*wall
            bandwhy="A2-fast PI 1% RDRAM/layout envelope, not CI"
        elif moe:
            cc=inputs.c["prediction"]
            aa,bb=cc["P1G_hold_sensitivity_band_ms"]
            low,high=(aa-0.103,bb+0.103) if c["router_placement"]=="defer" else (aa-0.4,bb+13.9)
            bandwhy="frozen held-out C P1G and router session dispersion, not CI"
        else:
            uncertainty=0.213259+wall*(.03 if c["ffn"]!=1344 else 0.)+wall*(.02 if c["groups"]==6 else 0.)
            uncertainty+=wall*(.01 if c["pi"]=="fast" else 0.)
            low,high=wall-uncertainty,wall+uncertainty
            bandwhy="source-derived extrapolation envelope, NOT calibrated CI"
        entry=matching_registry_entry(c,case,moe,inputs)
        result["cases"][case]={
          **({"heldout_verdict":{
              "freeze_id":entry["id"],"overall_status":entry["status"],
              "case_status":entry.get("case_verdicts",{}).get(case,{}).get("status",entry["status"]),
              "provisional":entry.get("case_verdicts",{}).get(case,{}).get("provisional",False),
              "n_pairs":entry.get("case_verdicts",{}).get(case,{}).get("n"),
              "score_path":entry["score_path"]}} if entry else {}),
          **{k:number(t[k],label,source) for k in
             ("wall_ms_per_token","PI_busy_ms","PI_idle_ms","CPU_busy_ms",
              "RSP_busy_ms","SD_busy_ms","PI_fence_wait_ms","RSP_exposed_wait_ms","SD_PI_wait_ms")},
          "band_low_ms":number(low,label,bandwhy),
          "band_high_ms":number(high,label,bandwhy),
          "tokens_per_second":number(1000/wall,label,source),
        }
    actual=timings.get(selected)
    if actual:
        binding=("PI" if actual["PI_fence_wait_ms"]>0.01 else
                 "RSP" if actual["RSP_busy_ms"]>=actual["CPU_busy_ms"] else "CPU")
        result["binding_resource"]=binding
    result["selected_case"]=selected
    result["status"]="ANALYTIC-ONLY" if unmodeled else ("EXTRAPOLATED" if
               (c["engram_layout"]=="packed15" or
                expected_evidence(c,selected,moe,unmodeled,inputs)[0]=="EXTRAPOLATED")
               else "HELD-OUT-VALIDATED")
    if unmodeled:result["issues"]=[unmodeled]
    return result


def summary(result):
    cfg=result["configuration"]
    prefix=f"G{cfg['groups']}×{cfg['layers_per_group']}×R{cfg['loops']} F{cfg['ffn']} PI={cfg['pi']}"
    if cfg["moe_shared"] is not None:
        prefix+=(f" MoE Fs{cfg['moe_shared']} E{cfg['experts']} Fe{cfg['expert_ffn']}"
                 f" top-{cfg['top_k']} router={cfg['router_placement']}"
                 f" Engram={cfg['engram_implementation']}")
    cases=[]
    for name,values in result["cases"].items():
        value=values["wall_ms_per_token"]
        if value["value"] is None:cases.append(f"{name}=blank[{value['evidence']}]")
        else:
            lo=values["band_low_ms"]["value"]; hi=values["band_high_ms"]["value"]
            t=values["tokens_per_second"]["value"]
            verdict=values.get("heldout_verdict")
            tag=(f" (heldout:{verdict['freeze_id']} {verdict['case_status']}"
                 + (f" n={verdict['n_pairs']}" if verdict['n_pairs'] else "")
                 + (" provisional" if verdict["provisional"] else "") + ")" if verdict else "")
            cases.append(f"{name}={value['value']:.3f}ms [{lo:.2f},{hi:.2f}] {t:.3f}tok/s {value['evidence']}{tag}")
    geo=result["constraints"]
    sizes=("; cart={:,}/{:,} RDRAM={:,} ({:,} strict/{:,} stretch) SD table+reserve={:,}/{:,} SDread/tok={:,} trunk={:,} engram={:,} unique={:,} active={:,}".format(
         geo["cart_bytes"]["value"],geo["cart_limit_bytes"]["value"],
         geo["RDRAM_high_water_bytes"]["value"],geo["RDRAM_strict_bytes"]["value"],
         geo["RDRAM_stretch_bytes"]["value"],geo["SD_required_bytes"]["value"],
         geo["SD_limit_bytes"]["value"],geo["SD_bytes_read_per_token"]["value"],
         geo["trunk_unique_parameters"]["value"],geo["engram_parameters"]["value"],geo["unique_parameters"]["value"],
         geo["active_parameters_per_token"]["value"]) if geo else "")
    if geo and geo.get("RDRAM_estimate_kind")=="lower_bound_top1_slots_only":
        sizes+=" [RDRAM LOWER BOUND: top-k expert buffers and stretch-tier fit unknown]"
    busy=""
    selected=result["cases"].get(result.get("selected_case"),{})
    if selected and selected.get("wall_ms_per_token",{}).get("value") is not None:
        busy=" CPU/RSP/PI/SD={:.2f}/{:.2f}/{:.2f}/{:.2f}ms PI-fence={:.2f}ms RSP-wait={:.2f}ms".format(*[
          selected[k]["value"] for k in ("CPU_busy_ms","RSP_busy_ms","PI_busy_ms",
             "SD_busy_ms","PI_fence_wait_ms","RSP_exposed_wait_ms")])
    return (f"#{result['index']} {prefix} {result['status']} "
            + ("; ".join(cases) if cases else "NO TIMING")
            + f" bottleneck={result['binding_resource'] or 'unmodeled'}"+busy+sizes+" [capacity: ANALYTIC-ONLY]"
            + (" WHY: "+"; ".join(result["issues"]) if result["issues"] else ""))


def output_target(out):
    target=Path(out).expanduser().resolve()
    # Underlying package is read-only for every invocation, including
    # frozen, results and the module's __pycache__; out is a separate tree.
    if target==REPO or target==HERE or HERE in target.parents or target in HERE.parents:
        raise ValueError("--out must be outside the simulator source tree and repository root")
    if target.exists() and not target.is_dir():raise ValueError("--out must be a directory")
    if (target/"predictions.json").is_symlink() or (target/"predictions.csv").is_symlink():
        raise ValueError("refusing output symlink")
    return target


def parser():
    p=argparse.ArgumentParser(description="Tensor64 panelist event-SIM front door; no console, no writes outside --out")
    p.add_argument("--lean", action="store_true", help="opt-in calibrated G3 lean ring sensitivity model")
    p.add_argument("--lean-slots", type=int, choices=(2,3), default=3)
    p.add_argument("--lean-prefetch-bytes", type=int, default=0)
    p.add_argument("--shapes",type=Path,help="CSV of proposal shapes; column names match CLI flag names")
    p.add_argument("--out",required=True,help="private output folder for this panelist")
    for key in ("groups","layers-per-group","loops","ffn","moe-shared",
                "ffn-state-gap-after-gate-bytes","experts","expert-ffn","top-k","engram-reads",
                "engram-heads","engram-dhead","engram-bits"):
        p.add_argument("--"+key,type=int,default=None)
    p.add_argument("--engram-layout",choices=("slot128","packed15"),default=None,
                   help="SD sector packing; packed15 has opt-in dense ROWS12 source/build support, unvalidated physical timing")
    p.add_argument("--engram-rows",help="comma list of row counts per Engram order, default 98317,163841")
    p.add_argument("--engram-orders",help="comma list of orders, default 2,3")
    p.add_argument("--sd-policy",choices=("hold","sched"))
    p.add_argument("--pi",choices=("ctrl","fast"))
    p.add_argument("--engram-implementation",choices=("real","standin"))
    p.add_argument("--router-placement",choices=("defer","block","none","current"))
    p.add_argument("--stage-check",action="store_true",help="A historical stage-check ROM only; not a panelist deployment")
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    output=output_target(args.out)
    if args.lean:
        if args.shapes or args.stage_check or any(getattr(args, k, None) is not None for k in FIELDS):
            raise ValueError("--lean is an exact opt-in workload, not a generic shape override")
        from .lean_runtime import calibrate, prefetch_prediction
        cal = calibrate()
        variants = cal["variants"]
        policy = prefetch_prediction(args.lean_slots, args.lean_prefetch_bytes)
        predicted = policy["point_ms"]
        band = policy["sensitivity_ms"]
        doc = {"schema": "Tensor64 lean coarse event SIM v1", "evidence": "EXTRAPOLATED",
               "configuration": {"architecture_sha256_prefix": "e86cfa93", "context": 256,
                                 "head": "rank128-16k", "engram": "real SD8", "shared_ffn": 704,
                                 "expert_ffn": 640, "top_k": 1, "ring_slots": args.lean_slots},
               "wall_ms_per_token": predicted, "sensitivity_ms": band, "prefetch": policy, "calibration": cal,
               "disclaimer": "Uniform layer/PI costs, fitted CPU phase, baseline residual. Sensitivity is not CI; SP vs RSP service and contention are unmeasured."}
        output.mkdir(parents=True,exist_ok=True)
        temp = output / "predictions.json.tmp"
        if temp.is_symlink(): raise ValueError("refusing output temporary symlink")
        temp.write_text(json.dumps(doc, sort_keys=True, indent=2) + "\n")
        os.replace(temp, output / "predictions.json")
        print(f"lean slots={args.lean_slots}: {predicted:.3f} ms/token EXTRAPOLATED; sensitivity {band}")
        return 0
    if args.lean_slots != 3 or args.lean_prefetch_bytes:
        raise ValueError("--lean-slots and --lean-prefetch-bytes require --lean")
    base={k:getattr(args,k,None) for k in FIELDS}
    base={k:v for k,v in base.items() if v is not None}
    if args.stage_check:base["stage_check"]=True
    if args.shapes:
        with args.shapes.open(newline="") as f:
            reader=csv.DictReader(f)
            if not reader.fieldnames:raise ValueError("CSV requires header")
            normalized=[k.replace("-","_") for k in reader.fieldnames]
            if len(set(normalized))!=len(normalized):
                raise ValueError("duplicate CSV columns after hyphen/underscore normalization")
            if set(normalized)-set(FIELDS)-{"name","stage_check"}:
                raise ValueError("unknown CSV columns: "+str(set(normalized)-set(FIELDS)-{"name","stage_check"}))
            proposals=[{**base,**{k.replace("-","_"):v for k,v in line.items() if v not in (None,"")}}
                       for line in reader]
        if not proposals:raise ValueError("empty shape CSV")
    else:proposals=[base]
    inp=VerifiedInputs()
    done=[]
    for i,entry in enumerate(proposals,1):
        if isinstance(entry.get("stage_check"),str):
            entry["stage_check"]=entry["stage_check"].lower() in ("1","true","yes")
        record=predict_one(entry,i,inp)
        if "name" in entry:record["name"]=entry["name"]
        done.append(record)
    output.mkdir(parents=True,exist_ok=True)
    doc={"schema":"Tensor64 panelist event-SIM v1",
         "disclaimer":"Simulator numbers are SIM, not measurements. Labels are item-specific.",
         "rows":done}
    def atomic(path,content):
        temp=path.with_name(path.name+".tmp")
        if temp.is_symlink():raise ValueError("refusing output temporary symlink")
        with temp.open("w",encoding="utf8") as f:f.write(content)
        os.replace(temp,path)
    atomic(output/"predictions.json",json.dumps(doc,sort_keys=True,indent=2)+"\n")
    if args.shapes:
        import io
        f=io.StringIO()
        w=csv.writer(f,lineterminator="\n")
        headers=["index","name","status","issues",*FIELDS,"case","ms_token",
                 "band_low_ms","band_high_ms","tok_s","label",
                 "binding_resource","PI_busy_ms","PI_idle_ms","CPU_busy_ms",
                 "RSP_busy_ms","SD_busy_ms","PI_fence_wait_ms","RSP_exposed_wait_ms",
                 "unique_params","active_params","trunk_params","engram_params","cart_bytes","rdram_bytes",
                 "SD_table_bytes","SD_required_bytes","SD_bytes_read_per_token","SD_budget_bytes","capacity_evidence"]
        w.writerow(headers)
        for rec in done:
            for case,item in (rec["cases"].items() if rec["cases"] else [(None,{})]):
                def v(metric):
                    return item.get(metric,{}).get("value")
                cons=rec["constraints"]
                def m(key):return cons.get(key,{}).get("value")
                w.writerow([rec["index"],rec.get("name",""),rec["status"],
                 "; ".join(rec["issues"]),*[rec["configuration"].get(k) for k in FIELDS],
                 case,v("wall_ms_per_token"),v("band_low_ms"),v("band_high_ms"),
                 v("tokens_per_second"),item.get("wall_ms_per_token",{}).get("evidence","REFUSED"),
                 rec["binding_resource"],*[v(k) for k in
                   ("PI_busy_ms","PI_idle_ms","CPU_busy_ms","RSP_busy_ms",
                    "SD_busy_ms","PI_fence_wait_ms","RSP_exposed_wait_ms")],
                 m("unique_parameters"),m("active_parameters_per_token"),
                 m("trunk_unique_parameters"),m("engram_parameters"),
                 m("cart_bytes"),m("RDRAM_high_water_bytes"),
                 m("SD_table_image_bytes"),m("SD_required_bytes"),m("SD_bytes_read_per_token"),
                 m("SD_limit_bytes"),"ANALYTIC-ONLY"])
        atomic(output/"predictions.csv",f.getvalue())
    for entry in done:print(summary(entry))
    return 0


if __name__=="__main__":
    raise SystemExit(main())

"""Increment 5: immutable-before-console SHAPE forecast (SIM only).

The *only* timed input files are the preexisting SOL10 CDB3 and stage-control
p5_steady and p5_sd8_hold_steady traces. No g4l3/g5l2 shape capture exists or
is accessed. Old stand-in traces are structure-only in tests.
"""
from __future__ import annotations
import hashlib,json
from pathlib import Path
from statistics import median
from .calibration import calibrate
from .shape_generator import generate,signature
from .resim import TokenSim
from .trace import TICKS_HZ

SHAPE_ROOT=Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_shape/builds_pad8192_v1")
BROOT=Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_sol10/captures_g5l2_real")
BSESSIONS=("20261022T104303Z_g5l2_real_s1",
 "20261022T105934Z_g5l2_real_s3",
 "20261022T110609Z_g5l2_real_s4")
AROOT=Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_sol10/captures_stage_boundary")
ASESSIONS=("20261022T155408Z_g5l2_stage_s1",
 "20261022T160240Z_g5l2_stage_s2_attempt1",
 "20261022T161111Z_g5l2_stage_s3_attempt1")
SHAPES={"g4l3":(4,3,"596ad1e6"),"g5l2":(5,2,"38e73a81")}
CASES={"p5_steady":"none","p5_sd8_hold_steady":"hold",
       "p5_sd8_sched_steady":"sched"}
FROZEN=Path(__file__).parent/"frozen/heldout_shape_g4l3_vs_g5l2_prediction.json"

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ms(t):return t*1000/TICKS_HZ

def validate_builds():
    sources={}
    for name,(g,loops,prefix) in SHAPES.items():
        base=SHAPE_ROOT/name
        manifest=base/"manifest.json"
        d=json.loads(manifest.read_text())
        if not d["rom_sha256"].startswith(prefix):raise RuntimeError(f"ROM SHA mismatch {name}")
        if (d["groups"],d["loops_per_group"],d["loads_per_step"],d["passes_per_step"]) != (
                g,loops,2*g,2*g*loops):
            raise RuntimeError(f"manifest geometry mismatch {name}")
        flags=" ".join(d["build_command"]+d["build_flags"])
        for must in (f"X5V6_G={g}",f"X5V6_R={loops}",
                     "X5V6_ENGRAM_REAL=1","X5V6_MOE_E=0",
                     "X5V6_SD_BRAM=0","X5V6_TEXT_PAD=8192"):
            if must not in flags:raise RuntimeError(f"unexpected build flags: {name} missing {must}")
        for forbidden in ("X5V6_SD_STAGE_CHECK=1","X5V6_A2=1","X5V6_A2_ROUTER_DEFER=1"):
            if forbidden in flags:raise RuntimeError(f"unexpected enabled policy {name} {forbidden}")
        src=base/"source/benchmarks/n64/e2e_decoder_v1"
        files=("x5v6_main.c","x5v6_ring_sched.h","x5v6_chain.h","e2e_core.c")
        f={key:sha(src/key) for key in files}
        content={key:(src/key).read_text() for key in files[:3]}
        for expected in ("ring_load_id(s->model_pass_index, group, layer)",
                         "ring_pass_start(&chain.ring, step, group, loop, layer)",
                         "chain_token_end()", "ring_may_issue(",
                         "while (chain.finalized <= k)"):
            if expected not in content["x5v6_main.c"]:
                raise RuntimeError(f"ROM main scheduling rule missing {name}: {expected}")
        for expected in ("ring_load_id(unsigned step, unsigned group, unsigned layer)",
                         "load % RING_SLOTS", "ring_slot_free("):
            if expected not in content["x5v6_ring_sched.h"]:
                raise RuntimeError(f"ROM ring scheduling rule missing {name}: {expected}")
        alias=base/"icache_alias_check.txt"
        audit=json.loads(alias.read_text())
        if audit.get("any_overlap") is not False or len(audit.get("results",[]))!=4:
            raise RuntimeError(f"alias overlap or malformed guard: {name}")
        sources[name]={"ROM_SHA256":d["rom_sha256"],"manifest_sha256":sha(manifest),
                       "source_hashes":f, "groups":g,"loops_per_group":loops,
                       "loads_per_step":2*g,"passes_per_step":2*g*loops,
                       "manifest_alias_check":d["alias_check"],
                       "icache_guard_sha256":sha(alias),"icache_any_overlap":audit["any_overlap"]}
    if sources["g4l3"]["source_hashes"]!=sources["g5l2"]["source_hashes"]:
        raise RuntimeError("source snapshot mismatch between same-generation ROMs")
    return sources

def forecast(c,groups,loops,case):
    generated=generate(c,groups,loops)
    policy=CASES[case]
    m=TokenSim(generated,policy,stage_check=False,groups=groups,loops=loops)
    p=m.run()
    def overlaps(kind,a,b):
        return sum(max(0,min(end,b)-max(start,a))
                   for label,start,end,_ in p.operation_spans if label==kind)
    per=[]
    for tok in (1,2):
        start,end=p.token_starts[tok],p.token_starts[tok+1]
        wall=end-start
        busy=overlaps("pi",start,end)
        blocked=overlaps("pi_fence",start,end)
        # All ten/fewer fences charge a real CPU poll overhead, separately.
        fence_overhead=sum(max(0,min(b,end)-max(a,start))
            for key,a,b,label in p.operation_spans
            if key=="cpu" and label=="fence_poll_overhead")
        jobs=[x for x in m.sd_service_records if x["token"]==tok]
        per.append({
           "token":tok,"wall_ms":ms(wall),
           "ring_fence_blocked_ms":ms(blocked),
           "ring_fence_poll_cpu_ms":ms(fence_overhead),
           "ring_fence_total_ms":ms(blocked+fence_overhead),
           "PI_busy_ms":ms(busy),
           "PI_idle_ms":ms(wall-busy),
           "PI_busy_fraction":busy/wall,
           "SD_job_start_from_TOKEN_BEG_ms":[ms(x["start_tick"]-start) for x in jobs],
           "SD_job_reason_codes":[x["job_reason_code"] for x in jobs],
           "SD_job_reasons":[x["reason"] for x in jobs],
        })
    issues=[int(z.rsplit(":",1)[1]) for t,z in p.timeline if z.startswith("pi:issue:")]
    # Baseline k2 in-flight in prewindow, but SD hold/sched issues k2
    # after the initial synchronous token-0 service. Both monotonic.
    expected=list(range(124*2*groups+(3 if policy=="none" else 2),(124+4)*2*groups))
    if issues!=expected:raise RuntimeError(f"shape PI issue sequence not monotonic G={groups}")
    summaries={key:sum(row[key] for row in per)/len(per)
       for key in ("ring_fence_blocked_ms","ring_fence_poll_cpu_ms",
                   "ring_fence_total_ms","PI_busy_ms","PI_idle_ms")}
    return {"label":"SIM, no shape physical capture", "wall_ms_per_token":p.ms(),
            "steady_TOKEN_BEG_periods_ms":[x["wall_ms"] for x in per],
            "steady_tokens":per,"steady_per_token_resource_means_ms":summaries,
            "total_fence_ready":p.counters["cache_fence_ready"],
            "total_PI_started_including_pre_window":p.counters["pi_started"],
            "total_RSP_commands":p.counters["rsp_submits"],
            "PI_issue_order_first_last_and_count":[issues[0],issues[-1],len(issues)],
            "SD_token_0_reason_code":m.sd_service_records[0]["job_reason_code"]
                                     if m.sd_service_records else None,
            "SD_token_3_reason_code":m.sd_service_records[-1]["job_reason_code"]
                                     if m.sd_service_records else None,
            }

def main():
    source=validate_builds()
    cals={}
    hashes={}
    for pool,root,sessions in (("B",BROOT,BSESSIONS),("A",AROOT,ASESSIONS)):
        for case in ("p5_steady","p5_sd8_hold_steady"):
            c=calibrate(case,capture_root=root,sessions=sessions)
            cals[(pool,case)]=c
            for path in c.input_paths: hashes[path]=sha(path)
    # B is target-match (no stage callback) calibration authority, A supplies
    # permitted independent ROM/layout-transfer dispersion only.
    chosen={case:cals[("B","p5_steady" if case=="p5_steady" else "p5_sd8_hold_steady")]
            for case in CASES}
    predictions={}
    for name,(g,loops,prefix) in SHAPES.items():
        predictions[name]={case:forecast(chosen[case],g,loops,case) for case in CASES}
    for case in CASES:
        cc=chosen[case];p=predictions["g5l2"][case]["wall_ms_per_token"]
        orig=TokenSim(cc,CASES[case],stage_check=False).run().ms()
        if abs(p-orig)/orig>0.001:
            raise RuntimeError("g5l2 generated control is >0.1% from B")
    deltas={case:predictions["g4l3"][case]["wall_ms_per_token"]
                   - predictions["g5l2"][case]["wall_ms_per_token"] for case in CASES}
    samples=[]
    residual=[]
    for pool,root,sessions in (("B",BROOT,BSESSIONS),("A",AROOT,ASESSIONS)):
        for i,s in enumerate(sessions):
            b=calibrate("p5_steady",i,capture_root=root,sessions=sessions)
            h=calibrate("p5_sd8_hold_steady",i,capture_root=root,sessions=sessions)
            residual += [abs(TokenSim(b,"none",stage_check=False).run().ms()-ms(b.observed_periods[0])),
                         abs(TokenSim(h,"hold",stage_check=False).run().ms()-ms(h.observed_periods[0]))]
            record={"pool":pool,"session":s,"cases":{}}
            for case in CASES:
                c=b if case=="p5_steady" else h
                pp={name:forecast(c,g,r,case)["wall_ms_per_token"]
                      for name,(g,r,_) in SHAPES.items()}
                record["cases"][case]={"g4l3_ms":pp["g4l3"],"g5l2_ms":pp["g5l2"],
                                       "paired_delta_ms":pp["g4l3"]-pp["g5l2"]}
            samples.append(record)
    max_err=max(residual)
    bands={}
    for case in CASES:
        bands[case]={}
        for field in ("g4l3_ms","g5l2_ms","paired_delta_ms"):
            vals=[x["cases"][case][field] for x in samples]
            bands[case][field]=[min(vals)-max_err,max(vals)+max_err]
    meta={
        "kind":"Tensor64 heldout SHAPE event token simulator v1 pre-console freeze",
        "evidence_type":"SIM predictions, no new shape-console capture or shape timing in inputs",
        "source_generation_commit":"25f07e30382dcfa6833cd316f3a87c03595e446c",
        "source_builds":source,
        "allowed_calibration":{
          "point_estimate":"SOL10 CDB3 g5l2 real e8319b67 s1/s3/s4 p5_steady and p5_sd8_hold_steady",
          "sensitivity_only":"SOL10 stage ROM g5l2 s1/s2/s3 p5_steady and p5_sd8_hold_steady",
          "trace_sha256":hashes},
        "geometry_rule":"k=step*(2*G)+2*g+l, slot k%3; only first loop fences/maps, last loop retires; PI ISR chained when cart and slot free; token_end retires last pass and starts next token preload",
        "third_loop_hypothesis":"HYPOTHESIS: r=2 uses r=1 class of each group/layer for all CPU gaps, RSP command timings and cache operations, because x5v6 core uses r==0 for QKV special case, otherwise the same streamed pass. No r=2 MEASURED-PHYS durations were used.",
        "extra_assumptions":"F=1344 and tensor geometry fixed across shapes; PI transfer median at same group/layer g0-g3 reused from g5l2, SD duration unchanged; same-generation 8192 text pad clears known alias guard but new placement latency not modeled; warm-up k2 completion residual transferred.",
        "structure_gates":{
          "generated_g5l2":"p5_steady 10396/10396 and hold 10451/10451, zero op mismatches",
          "g5l2_recalibrated_B":"generated p5, hold and sched wall equal B simulator exactly, <=0.1%",
          "old_g3l3":"8884 events exact, PI issues 21 exact; order only; no duration read",
          "old_g4l2":"8332 events exact, PI issues 29 exact; order only; no duration read",
        },
        "clock_Hz":TICKS_HZ,
        "forecast":predictions,
        "g4l3_minus_g5l2_paired_ms_per_token":deltas,
        "uncertainty":{
          "bands_ms_per_token":bands,
          "source":"six permitted calibration sessions, three CDB3 and three stage-ROM; min/max of independently resimulated paired outcomes, expanded by worst absolute in-sample steady/hold wall residual; NOT a statistical confidence interval and NOT validated against r=2 kernel timing",
          "maximum_in_sample_wall_residual_ms":max_err,
          "permitted_session_sensitivity":samples,
        },
        "future_verdict_gates":{
          "p5_steady_and_hold_paired_delta":"PASS abs prediction error <=10% measured paired delta each",
          "p5_sd8_sched_steady_paired_delta":"report only",
          "each_ROM_hold_wall":"PASS abs relative error <=1%",
          "g5l2_control_hold_wall":"PASS abs relative error <=0.5%",
          "minimum_physical_evidence":"three strict-PASS rotated paired rounds",
        },
    }
    if FROZEN.exists(): raise RuntimeError("shape artifact exists: refusing overwrite")
    FROZEN.write_text(json.dumps(meta,indent=2,sort_keys=True)+"\n")
    checksum=FROZEN.parent/"SHA256SUMS"
    if FROZEN.name in checksum.read_text():raise RuntimeError("existing shape checksum entry")
    with checksum.open("a") as f:f.write(f"{sha(FROZEN)}  {FROZEN.name}\n")
    print(json.dumps({"frozen":str(FROZEN),"sha256":sha(FROZEN),
           "walls":{sh:{case:round(x["wall_ms_per_token"],6)
                  for case,x in cases.items()} for sh,cases in predictions.items()},
           "deltas":deltas,
           "bands":bands,
           "max_calibration_residual":max_err},sort_keys=True))
if __name__=="__main__":main()

"""Pre-v2-score PI-fast forecast. NEVER open fv2_*/cv2_* captures.

V1 p5 fast is invalid and forbidden input. V1 SD hold/sched are permitted
to estimate speed ratio and honest uncertainty. All predictions are generated
by the corrected, source-driven token-boundary service, not the v1 old freeze.
"""
from __future__ import annotations
from pathlib import Path
from statistics import median
import hashlib,json
from .calibration import calibrate,_read
from .calibration_inputs import rate_csv
from .freeze_shape import BROOT,BSESSIONS,AROOT,ASESSIONS,CASES,ms
from .freeze_pifast import scaled,PI_RATIO
from .resim import TokenSim

ROOT=Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_pifast")
ROM={"ctrl":("builds_ctrl_v2","df9be62b"),
     "fast":("builds_fast_v2","50d8c135")}
V1_CTRL=("20261022T201925Z_ctrl_r1","20261022T204540Z_ctrl_r2",
         "20261022T205321Z_ctrl_r3")
V1_FAST=("20261022T203021Z_fast_r1","20261022T203801Z_fast_r2")
OUT=Path(__file__).parent/"frozen/heldout_pifast_v2_g5l2_prediction.json"
CORRECTION_COMMIT="87042eba19883b329d495dfd9e80402b07b90b14"

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def validate_roms():
    ans={}
    for key,(sub,prefix) in ROM.items():
        p=ROOT/sub/"g5l2"
        manifest=p/"manifest.json"
        j=json.loads(manifest.read_text())
        if not j["rom_sha256"].startswith(prefix):
            raise RuntimeError(f"{key} ROM SHA prefix mismatch")
        if (j["groups"],j["loops_per_group"],j["ffn"],j["engram"],j["moe_e"])!=(
                5,2,1344,"real",0):
            raise RuntimeError("v2 geometry/policy differs")
        flags=" ".join(j["build_command"]+j["build_flags"])
        if ("X5V6_PI_FAST=1" in flags)!=(key=="fast"):
            raise RuntimeError("fast flag mismatch")
        main=p/"source/benchmarks/n64/e2e_decoder_v1/x5v6_main.c"
        text=main.read_text()
        for term in ("sd_token_start(", "chain.sd_hold = 1;",
                     "sd_run_job(3u)", "if (!chain.pending)"):
            if term not in text:raise RuntimeError(f"missing token-start policy {term}")
        if key=="fast":
            for term in ("disable_interrupts();","PI_REG_STATUS & PI_STATUS_BUSY",
                          "x5_dom1_is(x5_dom1_pwd, x5_dom1_rls)","enable_interrupts();"):
                if term not in text:raise RuntimeError("fixed DOM1 source mismatch: "+term)
        ans[key]={"ROM_sha256":j["rom_sha256"],"manifest_sha256":sha(manifest),
                  "main_source_sha256":sha(main),"build_command":j["build_command"],
                  "PI_fast_enabled":key=="fast"}
    return ans

def source_rate_evidence():
    """No p5_steady fast trace; it is invalid in v1 by explicit owner ruling."""
    vals={}
    inp={}
    for rate,sessions in (("ctrl",V1_CTRL),("fast",V1_FAST)):
        samples=[]
        for name in sessions:
            for case in ("p5_sd8_hold_steady","p5_sd8_sched_steady"):
                p=ROOT/"captures"/name/"trace"/(case+".csv")
                actual=rate_csv(p)
                rows=_read(actual)
                inp[str(p)]=sha(actual)
                active={}
                for z in rows:
                    if z["kind"]=="PI_ISSUE":active[z["arg"]]=z["tick"]
                    elif z["kind"]=="PI_COMPLETE" and z["arg"] in active:
                        samples.append(z["tick"]-active.pop(z["arg"]))
        vals[rate]=median(samples)
    empirical=vals["fast"]/vals["ctrl"]
    return {"v1_only_valid_SD_dma_median_ticks":vals,
            "empirical_fast_to_ctrl":empirical,
            "independent_sweep_fast_to_ctrl":PI_RATIO,
            "allowlisted_v1_trace_sha256":inp}

def run(c,policy,ratio):
    cal=scaled(c,ratio) if ratio!=1 else c
    model=TokenSim(cal,policy,stage_check=False)
    p=model.run()
    busy=sum(max(0,min(e,p.token_starts[t+1])-max(s,p.token_starts[t]))
             for kind,s,e,_ in p.operation_spans for t in (1,2) if kind=="pi")/2
    fence=sum(max(0,min(e,p.token_starts[t+1])-max(s,p.token_starts[t]))
             for kind,s,e,_ in p.operation_spans for t in (1,2) if kind=="pi_fence")/2
    return {"wall_ms_per_token":p.ms(),"PI_busy_ms_per_token":ms(busy),
        "PI_idle_ms_per_token":p.ms()-ms(busy),
        "fence_block_ms_per_token":ms(fence),
        "token_periods_ms":[ms(p.token_starts[i+1]-p.token_starts[i]) for i in (1,2)],
        "SD_jobs":[{"token":x["token"],"reason":x["reason"],
                    "code":x["job_reason_code"],
                    "start_from_token_ms":ms(x["start_tick"]-p.token_starts[x["token"]])}
                   for x in model.sd_service_records if x["token"] in (1,2)],
        "spurious_SD_PI_wait_ms_per_token":ms(model.waits["sd_pi_wait"]/2)}

def main():
    roms=validate_roms()
    evidence=source_rate_evidence()
    # Point uses actual byte-exact v1 fast SD DMA ratio, not invalid p5_v1.
    speed=evidence["empirical_fast_to_ctrl"]
    controls={}
    for case,policy in CASES.items():
        c=calibrate("p5_steady" if policy=="none" else "p5_sd8_hold_steady",
                  capture_root=BROOT,sessions=BSESSIONS)
        controls[case]={
          "ctrl":run(c,policy,1.0),
          "fast":run(c,policy,speed),
        }
        controls[case]["fast_minus_ctrl_ms_per_token"]=(
            controls[case]["fast"]["wall_ms_per_token"]-
            controls[case]["ctrl"]["wall_ms_per_token"])
    series=[]
    err=0.
    for source,sessions in ((BROOT,BSESSIONS),(AROOT,ASESSIONS)):
        for idx,session in enumerate(sessions):
            p=calibrate("p5_steady",idx,capture_root=source,sessions=sessions)
            h=calibrate("p5_sd8_hold_steady",idx,capture_root=source,sessions=sessions)
            err=max(err,abs(TokenSim(p,"none",stage_check=False).run().ms()-ms(p.observed_periods[0])),
                abs(TokenSim(h,"hold",stage_check=False).run().ms()-ms(h.observed_periods[0])))
            item={"session":session,"point_from":str(source),"cases":{}}
            for case,policy in CASES.items():
                cal=p if policy=="none" else h
                val=[]
                for ratio in (PI_RATIO,speed):
                    z=run(cal,policy,ratio)
                    val.append({"rate":ratio,"fast_wall_ms":z["wall_ms_per_token"]})
                item["cases"][case]=val
            series.append(item)
    # Empirical v1 SIM-vs-PHYS residual is not an offset to tune predictions.
    # Include it ONLY on both sides of the uncertainty band.
    actual_v1={"p5_sd8_hold_steady":[835.456,835.418],
               "p5_sd8_sched_steady":[835.474,835.516]}
    empirical_residuals={}
    for case,values in actual_v1.items():
        empirical_residuals[case]=max(abs(controls[case]["fast"]["wall_ms_per_token"]-x)
                                     for x in values)
    worst_sd_error=max(empirical_residuals.values())
    bands={}
    for case in CASES:
        vals=[item["fast_wall_ms"] for s in series for item in s["cases"][case]]
        # Both rate-ranging and 1% layout/extra RDRAM-contention guard.
        # P5 v2 is HELD OUT: reuse only SD residual, never invalid p5 v1.
        extra=err+worst_sd_error+.01*max(vals)
        bands[case]={"ctrl_wall_ms_per_token":[controls[case]["ctrl"]["wall_ms_per_token"]-err,
                                          controls[case]["ctrl"]["wall_ms_per_token"]+err],
           "fast_wall_ms_per_token":[min(vals)-extra,max(vals)+extra],
           "construction":"six permitted calibration session walls × measured/sweep PI ratios min/max; expand both sides by worst valid v1 SD SIM/physical residual, slow-case calibration residual and 1% fast wall for unknown RDRAM contention/ROM layout. Descriptive, not CI."}
    meta={
      "kind":"Tensor64 event-SIM PI fast v2 held-out freeze",
      "status":"SIM PRE-CAPTURE v2, DO NOT revise after physical scoring",
      "fix_commit":CORRECTION_COMMIT,
      "ROMs":roms,
      "source_policy":"stream_token_end asserts chain.sd_hold before next preload, sd_token_start executes SD immediately (reason 3) if preceding PI is not pending; otherwise last-resort deferred SD. Fast DOM1 idle-spin+readback outside token window.",
      "no_leak":"No fv2_* or cv2_* capture opened. Old fast v1 p5 trace is INVALID and never read.",
      "PI_ratio_source":evidence,
      "calibration_point":"B CDB3 real e8319b67 s1/s3/s4 (p5_steady and p5_sd8_hold_steady only); A stage ROM calibration s1/s2/s3 sensitivity",
      "forecast":controls,"bands":bands,
      "empirical_v1_valid_SD_residual_for_bands_only_ms":empirical_residuals,
      "point_estimate_uses_no_v1_physical_wall_bias":True,
      "session_sensitivity":series,
      "limitations":"RSP/CPU concurrency and secondary CPU/RSP overlap beyond current serialized SimPy model are NOT implemented; increment 9. Faster PI can increase RDRAM contention, band only.",
    }
    if OUT.exists():raise RuntimeError("refusing v2 freeze overwrite")
    OUT.write_text(json.dumps(meta,sort_keys=True,indent=2)+"\n")
    checksum=OUT.parent/"SHA256SUMS"
    if OUT.name in checksum.read_text():raise RuntimeError("SHA entry collision")
    with checksum.open("a") as f:f.write(f"{sha(OUT)}  {OUT.name}\n")
    print(json.dumps({"v2_sha256":sha(OUT),"rate":speed,
         "predictions":{k:{"ctrl":v["ctrl"]["wall_ms_per_token"],
                          "fast":v["fast"]["wall_ms_per_token"],
                          "delta":v["fast_minus_ctrl_ms_per_token"],
                          "band":bands[k]} for k,v in controls.items()}},sort_keys=True))
if __name__=="__main__": main()

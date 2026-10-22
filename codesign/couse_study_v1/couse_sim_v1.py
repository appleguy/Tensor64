#!/usr/bin/env python3
"""Phase-1 read-only Tensor64 co-use study; no console or checkout writes.
SIM = pinned x5v6_phase_model_v3 and cdb3_moe_predict_v1, not hardware timing.
Traced engine intervals = MEASURED-PHYS, not additive/serial execution.
"""
from __future__ import annotations
import copy, hashlib, json, sys, statistics, subprocess
from pathlib import Path
ROOT=Path("/Volumes/NVM/AI Coding Projects/Tensor64")
SCRATCH=Path(__file__).resolve().parent
PRIVATE=Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6")
sys.path.insert(0, str(ROOT/"codesign/tools"))
import x5v6_phase_model_v3 as pm
import cdb3_moe_predict_v1 as moe
import resource_codesign_sweep_v1 as res

def git(*args):
    return subprocess.check_output(["git","-C",str(ROOT),*args],text=True).strip()

def measure():
    captures=sorted((PRIVATE/"captures_sol11_g5l2").glob("*real_g5l2/strict.json"))
    if len(captures)<2: raise RuntimeError(f"expected at least 2 CDB3 real captures, found {len(captures)}")
    results=[]
    for p in captures:
        doc=json.loads(p.read_text())
        if not doc["passed"]: raise RuntimeError(f"strict failed: {p}")
        row={"capture":str(p),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
        for case, x in doc["cases"].items():
            window=x["trace"]["window_ms"]
            engines=x["trace"]["engines"]
            row[case]={"window_ms":round(window,3),"wall_ms_per_token":x.get("ms_per_decoded_token"),
                       "rdram_highwater_bytes":x.get("rdram_highwater_bytes"),
                       "engine_busy_ms_per_token":{k:round(v["busy_ms"]/4,3) for k,v in engines.items()},
                       "engine_busy_pct_window":{k:round(100*v["busy_ms"]/window,2) for k,v in engines.items()},
                       "engine_idle_ms_per_token":{k:round(v["idle_ms"]/4,3) for k,v in engines.items()},
                       "max_pi_in_flight":x["trace"]["max_pi_in_flight"],
                       "sd":x.get("sd",{})}
        results.append(row)
    return results

def point(groups,shared=1344,expert_f=0,experts=0,top_k=0,router=True,extra_pass=0.0,
          sd_policy="p5_sd8_hold",loops=2):
    if experts and (shared+top_k*expert_f != 1344):
        raise ValueError("only fixed-active-F1344 aligned split modelled")
    if experts and (shared%64 or expert_f%64):
        raise ValueError("unaligned FFN forbidden")
    if experts:
        rate=moe.CPU_MMAC_S["point"] if router else 1e18
        add, extra_dmas, bytes_frac=moe.arm_terms(groups, experts, top_k, rate, moe.CALLS_MS["point"])
    else:
        add,extra_dmas,bytes_frac=0.0,0,0.0
    add+=extra_pass
    cal=copy.deepcopy(pm.CALIB)
    k=cal["f1344"]
    k["cpu_pass"]=[x+add for x in k["cpu_pass"]]
    if extra_dmas:
        k["dma_ms"]=k["dma_ms"]*(1+bytes_frac)+extra_dmas*(k["isr_issue"]+k["issue_lat"])
    out=pm.simulate("f1344",sd_policy,"steady",{"steady_gap_ms":pm.STEADY_GAP_MS},cal,groups,loops)
    dense=pm.simulate("f1344",sd_policy,"steady",{"steady_gap_ms":pm.STEADY_GAP_MS},copy.deepcopy(pm.CALIB),groups,loops)
    lo=hi=None
    if experts:
        a0,ed0,fr0=moe.arm_terms(groups,experts,top_k,
               moe.CPU_MMAC_S["hi"] if router else 1e18,moe.CALLS_MS["lo"])
        a1,ed1,fr1=moe.arm_terms(groups,experts,top_k,
               moe.CPU_MMAC_S["lo"] if router else 1e18,moe.CALLS_MS["hi"])
        lo=moe.run(groups,sd_policy,a0,ed0,fr0)
        hi=moe.run(groups,sd_policy,a1,ed1,fr1)
    return {"sim_ms_token":round(out["wall_period_ms"],3),
            "sim_uncertainty_band_ms":None if lo is None else [round(lo,3),round(hi,3)],
            "sim_delta_vs_dense_ms":round(out["wall_period_ms"]-dense["wall_period_ms"],3),
            "pi_busy_ms_token_sim":round(2*groups*k["dma_ms"],3),
            "cpu_busy_ms_token_sim":"SIM gap: cpu_pass includes RSP wait, not exclusive CPU activity",
            "rsp_busy_ms_token_sim":"SIM gap: stage-level RSP dispatch/microcode timing needed",
            "sd_busy_ms_token_sim":"SIM gap: policy schedules 8 SD reads, use 6.8-6.9 ms MEASURED-PHYS proxy",
            "router_cpu_ms_token_analytic":round(2*groups*512*experts/(moe.CPU_MMAC_S["point"]*1000),3) if experts and router else 0,
            "sd_policy":sd_policy,"sim_model":"x5v6_phase_model_v3 + cdb3_moe_predict_v1 H-CALLS/H-DMA2/H-ROUTER"}

def candidate(name,g,shared=1344,expert_f=0,experts=0,k=0,loops=2,router=True,
              rom_bytes=None,quality="HYPOTHESIS; no matched GPU quality result",gap=None):
    p=point(g,shared,expert_f,experts,k,router,loops=loops)
    layers=2*g
    attn=res.attn_params(2)
    router_p=512*experts if experts and router else 0
    active=layers*(attn+3*512*(shared+k*expert_f)+router_p)+8192*512
    total=layers*(attn+3*512*(shared+experts*expert_f)+router_p)+8192*512
    # Real CDB3 live allocations: 8,117,872. Router state and 3x DMA scale overhead only.
    rdram=8_117_872+(4*layers*512*experts if experts and router else 0)+(3*128*k if experts else 0) if g==5 and loops==2 else None
    p.update({"name":name,"groups":g,"loops":loops,"shared_width":shared,
              "experts":experts,"expert_width":expert_f,"top_k":k,
              "total_params_analytic":total,"active_params_analytic":active,
              "cart_sdram_rom_bytes_analytic":rom_bytes,
              "rdram_highwater_bytes_analytic":rdram,
              "rdram_strict_overshoot_bytes_analytic":rdram-7_597_480 if rdram else None,
              "rdram_stretch_margin_bytes_analytic":8_357_228-rdram if rdram else None,
              "sd_bytes_token_analytic":4096,
              "sd_table_stored_bytes_analytic":427_819_008,
              "quality_evidence":quality,"sim_gap":gap})
    return p

def main():
    captures=measure()
    (SCRATCH/"physical_utilization.json").write_text(json.dumps({"label":"MEASURED-PHYS",
        "note":"4-token engine-interval windows; busy percentages can overlap and must NOT be added",
        "captures":captures},indent=2)+"\n")
    rows=[
       candidate("CDB3 dense real Engram",5,rom_bytes=16_547_840,
                 quality="CDB3 GPU-quality comparison in S1 ledger; physical period 950.99 ms"),
       candidate("A2 top1 E10 s704+F640 CPU router",5,704,640,10,1,rom_bytes=63_600_640),
       candidate("A2 top1 E10 synthetic router",5,704,640,10,1,router=False,rom_bytes=63_600_640),
       candidate("A2 top2 E20 s704+2xF320",5,704,320,20,2,rom_bytes=63_651_840),
       candidate("g4 top1 E12 s704+F640",4,704,640,12,1,rom_bytes=None,
                 gap="ROM image estimate needs builder receipt, source states 59.80 MB rounded"),
       candidate("CDB3 shared-only extra CPU pass +1 ms",5,rom_bytes=16_547_840,
                 gap="Compute-only sensitivity, does not add model params"),
    ]
    rows[-1].update(point(5,extra_pass=1.0))
    for x in rows:
        if x["cart_sdram_rom_bytes_analytic"] is not None:
            x["cart_sdram_margin_bytes"]=64*1024*1024-x["cart_sdram_rom_bytes_analytic"]
    result={"label":"SIM/ANALYTIC + separately MEASURED-PHYS input",
       "source_repo_origin_main":git("rev-parse","origin/main"),
       "source_repo_local_main":git("rev-parse","HEAD"),
       "model_sources":{rel:hashlib.sha256((ROOT/rel).read_bytes()).hexdigest() for rel in
         ["codesign/tools/x5v6_phase_model_v3.py","codesign/tools/cdb3_moe_predict_v1.py",
          "codesign/tools/resource_codesign_sweep_v1.py"]},
       "warnings":["RDRAM estimate for A2 uses measured SOL11 real runtime high-water, NOT the older model-relevant 7,686,224 B",
                   "A2 SIM hold-schedule point is not a validated 2026-10-22 scheduled-SD point",
                   "g5 SD-gap callback model uses g4 phase and is known erroneous; no extrapolated schedule timing",
                   "Synthetic route is not quality-equivalent to trained/CPU router",
                   "CPU exclusive / RSP exclusive candidate engine times are a SIM gap, not the simulator's cpu_pass sum"],
       "rows":rows,
       "sim_sensitivity":{str(z):point(5,extra_pass=z) for z in [0,0.25,0.5,1,2,4]},
       "frozen_probe_predictions":[
          {"probe":"P1_A2_top1_synthetic_router","case":"p5_sd8_hold_steady",
           "prediction":point(5,704,640,10,1,False),
           "strict":"PASS, 2 transfers per load, max one PI DMA, image <=64MiB"},
          {"probe":"P2_A2_top1_cpu_router","case":"p5_sd8_hold_steady",
           "prediction":point(5,704,640,10,1,True),
           "strict":"PASS, host oracle checks all 4 timed tokens"},
          {"probe":"P3_A2_top2_s704_F320_E20","case":"p5_sd8_hold_steady",
           "prediction":point(5,704,320,20,2,True),
           "strict":"Design-only probe until top-2 runtime/oracle exists"}]
    }
    (SCRATCH/"candidate_sim.json").write_text(json.dumps(result,indent=2)+"\n")
    probes={"schema":"t64-couse-frozen-probes-v1","evidence":"SIM pre-physical",
            "origin_main":result["source_repo_origin_main"],
            "simulator_sha256":result["model_sources"],"probes":result["frozen_probe_predictions"]}
    (SCRATCH/"frozen_probes.json").write_text(json.dumps(probes,indent=2,sort_keys=True)+"\n")
    for row in rows:
        print(row["name"],"SIM",row["sim_ms_token"],"ms; image",row["cart_sdram_rom_bytes_analytic"],
              "RDRAM",row["rdram_highwater_bytes_analytic"])
    for p in captures:
        c=p["p5_sd8_hold_steady"]
        print("phys",p["capture"],"busy/token",c["engine_busy_ms_per_token"],
              "utilization",c["engine_busy_pct_window"],"RDRAM",c["rdram_highwater_bytes"])
if __name__=="__main__":main()

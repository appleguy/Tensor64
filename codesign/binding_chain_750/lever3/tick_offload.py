"""Uncertified Tick critical-path sensitivity for expert FFN and RMS+quant.

There is no measured RSP kernel for these FP32 CPU operators. The only pinned
RSP performance fact is 514 Ares cycles per 2048 INT4 GEMV MAC; applying that
throughput to sqrt/exp/normalization is not justified. Consequently price
explicit hypothetical RSP service at 0x / 0.5x / 1x / 1.5x observed CPU stage
time and show the *critical-path* result on the unchanged expanded graph.
"""
from dataclasses import replace
import json
from pathlib import Path
import re
from codesign.tick_e2e.full_expansion import expand_all
from codesign.tick_e2e.g3_recipe import compile_g3_reference
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.replay import replay
from codesign.tick_e2e.service_catalog import price_graph
from codesign.tick_e2e.tick import CONSERVATIVE_PROFILES
from codesign.tick_e2e.token_triage import TICKS_PER_MS

HERE=Path(__file__).resolve().parent
STAGE=Path("/Volumes/NVM/Tensor64-Private/working/b-7bk-stage-acc2-run1/stage_acc.json")
CPU_TICKS_PER_MS=TICKS_PER_MS
PHYSICAL_MS=783.774520
def one_service(ms,n):
    return round(ms*TICKS_PER_MS/n)
def critical(graph,prices):
    v=replay(replace(graph,complete=True,omissions=()),{},event_prices=prices)
    total=max(t.end for t in v)
    resources={r:sum(s.end-s.start for s in v if r in s.resources)
               for r in ("cpu","rsp","sp_dma","pi")}
    return total/TICKS_PER_MS, {r:100*v/total for r,v in resources.items()}

def main():
    src=json.loads(STAGE.read_text())
    stages={s["stage"]:s["cpu_only_ms"] for s in src["stages"]}
    graph=expand_all(compile_g3_reference(),overlap=True)
    catalog=price_graph(graph,**CONSERVATIVE_PROFILES)
    prices=dict(catalog.prices)
    unknown=[e for e in graph.events if e.service_ref and e.id not in prices]
    zero=Quantity(0,"cp0_tick","UNPRICED-NOT-ZERO",
                  "diagnostic zero in unfinished service graph")
    for e in unknown:prices[e.id]=zero
    matches={
      "expert_ffn_backend": lambda e: bool(re.fullmatch(r"p\d+\.(eg\.unpack|eu\.unpack|swiglu_expert)",e.id)),
      "norm_plus_activation_quant":lambda e: bool(re.fullmatch(r"p\d+\.norm_(q|ffn)",e.id)),
    }
    ms={"expert_ffn_backend":stages["expert_ffn_backend"],
        "norm_plus_activation_quant":stages["NORM"]+stages["QUANT"]}
    sample={}
    cases={}
    for rung,fn in matches.items():
        selected=[e for e in graph.events if fn(e)]
        assert len(selected)==(60 if rung=="expert_ffn_backend" else 40),(rung,len(selected))
        assert all(e.resources==("cpu",) for e in selected)
        sample[rung]={"events":len(selected),"each_price_ticks":one_service(ms[rung],len(selected)),
                      "cpu_only_stage_ms":ms[rung],
                      "anchor_operations":[e.id for e in selected[:6]]}
        for e in selected:
            prices[e.id]=Quantity(sample[rung]["each_price_ticks"],"cp0_tick",
                                  "STAGE-ACC-CPU-ONLY-CALIBRATED-SUM",
                                  "b-7bk-stage-acc2-run1/stage_acc.json")
    off_ms,off_util=critical(graph,prices)
    for rung,fn in matches.items():
        cases[rung]={}
        selected={e.id for e in graph.events if fn(e)}
        for factor in (0,0.5,1.0,1.5):
            graph_on=replace(graph,events=tuple(replace(e,resources=("rsp",)) if e.id in selected else e
                                      for e in graph.events))
            modified=dict(prices)
            for key in selected:
                modified[key]=Quantity(round(prices[key].value*factor),"cp0_tick",
                                       "HYPOTHETICAL-RSP-SERVICE",
                                       "no RSP vector kernel measured")
            total,occupancy=critical(graph_on,modified)
            cases[rung][str(factor)]={"critical_path_total_ms":round(total,6),
                "delta_wall_ms":round(total-off_ms,6),
                "saved_wall_ms":round(off_ms-total,6),
                "physical_anchor_scenario_ms":round(PHYSICAL_MS+total-off_ms,6),
                "cpu_stage_removed_ms":ms[rung],
                "rsp_service_assumption":"fraction of observed CPU service, no DMA or IMEM overhead",
                "rsp_util_diagnostic_pct":round(occupancy["rsp"],5)}
    out={"schema":"lever3-cpu-to-rsp-stage-tick-v1","physical_ref_ms":PHYSICAL_MS,
         "baseline_tick_ms":round(off_ms,6),"baseline_tick_util_diagnostic_pct":off_util,
         "measured_cpu_only_stage_ms":ms,"selected_event_coverage":sample,
         "scenarios":cases,"originally_unpriced_events":len(catalog.unpriced),
         "diagnostic_zeroed_events":len(unknown),"certified":False,
         "cannot_derive_actual_rsp_service_from_514_cycles_per_2048_gemv_macs":True,
         "warning":"CPU stage bins from hook-instrumented 806ms run, no measured RSP implementation for these FP32 operators; 0.0x is impossible lower bound, 0.5x speculation, 1.0x identical wall service, 1.5x same-op CPU 93.75MHz/RSP 62.5MHz clock ratio only. Unpriced DMA is not free."}
    (HERE/"OFFLOAD_PRICE.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    for rung in cases:
        print(rung,ms[rung],[(f,cases[rung][f]["saved_wall_ms"]) for f in cases[rung]],flush=True)
    print("base",off_ms,"unpriced",len(unknown),flush=True)
if __name__=="__main__":main()

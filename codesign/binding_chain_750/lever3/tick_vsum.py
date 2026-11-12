#!/usr/bin/env python3
"""G3 Tick counterfactual for VSum, intentionally uncertified.

Exact expanded dependency graph with the same K/V compute/SP DMA service.
On arm removes second V unpack, second V cache invalidation and checked add.
The checked add was UNPRICED in Tick; allocate the stage-acc residual across
its 160 calls as a conditional calibration, not a measured standalone price.
All remaining unknown events are diagnostic-zeroed. This is NOT a physical
or RSP-vs-C timing claim; new one-command queue saving is omitted.
"""
from dataclasses import replace
import json
from pathlib import Path

from codesign.tick_e2e.full_expansion import expand_all
from codesign.tick_e2e.g3_recipe import compile_g3_reference
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.replay import replay
from codesign.tick_e2e.service_catalog import price_graph
from codesign.tick_e2e.tick import CONSERVATIVE_PROFILES
from codesign.tick_e2e.token_triage import TICKS_PER_MS

HERE=Path(__file__).resolve().parent
STAGE=Path("/Volumes/NVM/Tensor64-Private/working/b-7bk-stage-acc2-run1/stage_acc.json")
PHYSICAL_MS=783.774520
RSP_HZ=62_500_000

def main() -> None:
    acc=json.loads(STAGE.read_text())
    v=[x for x in acc["stages"] if x["stage"]=="attn_V_unpack_sum"]
    assert len(v)==1 and abs(v[0]["cpu_only_ms"]-7.40235)<0.01
    stage_ms=v[0]["cpu_only_ms"]
    graph=expand_all(compile_g3_reference(),overlap=True)
    catalog=price_graph(graph,**CONSERVATIVE_PROFILES)
    prices=dict(catalog.prices)
    second_inv=[e for e in graph.events if e.id.endswith(".attention.value.second_invalidate")]
    first_inv=[e for e in graph.events if e.id.endswith(".attention.value.first_invalidate")]
    first_unpack=[e for e in graph.events if ".attention.value" in e.id and e.id.endswith(".unpack_first")]
    second_unpack=[e for e in graph.events if ".attention.value" in e.id and e.id.endswith(".unpack_second")]
    reduce=[e for e in graph.events if ".attention.value" in e.id and e.id.endswith(".reduce")]
    assert [len(x) for x in (first_inv,second_inv,first_unpack,second_unpack,reduce)]==[20,20,160,160,160]
    known=sum(prices[e.id].value for e in first_inv+second_inv+first_unpack+second_unpack)/TICKS_PER_MS
    # Account for CPU add/check code absent from the current service catalog.
    # Stage-acc timing is 806ms instrumented vs 783.8 physical (hooks ~23ms).
    fitted_check=max(0,stage_ms-known)
    check_price=round(fitted_check*TICKS_PER_MS/len(reduce))
    proxy=Quantity(check_price,"cp0_tick","CONDITIONAL-V-STAGE-RESIDUAL",
                   "b-7bk-stage-acc2-run1/stage_acc.json")
    zero=Quantity(0,"cp0_tick","UNPRICED-DIAGNOSTIC-ZERO",
                  "not validated, never interpret as real zero")
    for e in reduce: prices[e.id]=proxy
    unpriced=[e for e in graph.events if e.service_ref and e.id not in prices]
    for e in unpriced: prices[e.id]=zero
    fmt=lambda ms:round(ms,6)
    def perform(p):
        spans=replay(replace(graph,complete=True,omissions=()),{},event_prices=p)
        total=max(s.end for s in spans)
        resources={resource:sum(s.end-s.start for s in spans if resource in s.resources)
                   for resource in ("cpu","rsp","sp_dma","pi")}
        return {"total_ms":fmt(total/TICKS_PER_MS),
                "occupancy_model_pct":{k:fmt(100*v/total) for k,v in resources.items()}}
    off=perform(prices)
    changed=dict(prices)
    for e in second_inv+second_unpack+reduce: changed[e.id]=zero
    on=perform(changed)
    removed_ms=(sum(prices[e.id].value for e in second_inv+second_unpack+reduce)/TICKS_PER_MS)
    # A second V RSP command is also removed, but Tick cannot price its
    # exposed dispatch cost. The previously measured K+V halves gain is
    # only 0.447 ms/token, not a per-command latency.
    data={"schema":"g3-lever3-vsum-tick-conditional-v1",
          "physical_baseline_ms":PHYSICAL_MS,
          "target_ms":750.0,
          "stage_acc_instrumented_total_ms":acc["total"]["ms_per_token"],
          "stage_acc_cpu_only_ms":acc["total"]["cpu_only_ms"],
          "v_stage_cpu_only_ms":stage_ms,
          "v_stage_catalog_known_ms":fmt(known),
          "v_stage_unpriced_check_fit_ms":fmt(fitted_check),
          "v_cpu_work_removed_if_exposed_ms":fmt(removed_ms),
          "unchanged_first_unpack_ms":fmt(sum(prices[e.id].value for e in first_inv+first_unpack)/TICKS_PER_MS),
          "rungs":{
            "a_vsum":{"off_tick_ms":off["total_ms"],"on_tick_ms":on["total_ms"],
                "delta_tick_ms":fmt(on["total_ms"]-off["total_ms"]),
                "physical_anchor_conditional_ms":fmt(PHYSICAL_MS+on["total_ms"]-off["total_ms"]),
                "additional_rsp_mac":0,"extra_rsp_bank_data_bytes":256,
                "rsp_work_assumption":"same 16 V chunks; one header, zero and result DMA instead of two"},
            "b_rsp_fixed_softmax":{"status":"NO-GO pending RSP/C parity and path improvement",
                "prior_lane_tick_nominal_ms":805.305,
                "new_rsp_body_single_cycle_lower_ms":75.0528},
            "c_fused_head":{"status":"STOP: b not positive or RSP/C validated",
                "prior_lane_tick_nominal_ms":804.411}
          },
          "off_occupancy_model_pct":off["occupancy_model_pct"],
          "on_occupancy_model_pct":on["occupancy_model_pct"],
          "priced_events_initial":len(catalog.prices),
          "unpriced_events_original":len(catalog.unpriced),
          "unpriced_events_zero_diagnostic":len(unpriced),
          "graph_complete":graph.complete,"certified":False,
          "unmodeled_delta":"V command/KO reset/output DMA fewer; SP DMA timing not calibrated",
          "uncertainty":"Tick omits unpriced SP DMA and RSP chunks; fitted checked add from an 806ms hook-instrumented run; no physical CPU/RSP utilization; sign and magnitude not guaranteed"}
    (HERE/"TICK.json").write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"rungs":data["rungs"],"v_removed_ms":removed_ms,
                      "off":off,"on":on,"unpriced":len(unpriced)},indent=2))

if __name__=="__main__":
    main()

#!/usr/bin/env python3
"""Rerun G3 VSum counterfactual with lossless CPU class prices; compare ABBA.

No physical variant device-exclusive timing source exists in the six control
captures. Never fit the unpriced RSP/SP DMA/PI interaction to the ABBA wall.
Historical frozen predictions are preserved and their misses reported.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from collections import Counter

from .certify_trace import PROFILES
from .full_expansion import expand_all
from .g3_recipe import compile_g3_reference
from .inventory import Quantity
from .physical_cpu_pricing import price_measured_cpu
from .physical_rsp_command_pricing import apply_rsp_command_envelope,verified_command_sample
from .vsum_counterfactual import shape_delta
from .study_unpriced_pricing import price_new_services
from .replay import replay
from .service_catalog import price_graph
from .token_triage import TICKS_PER_MS

ROOT=Path(__file__).resolve().parents[2]
TICK_DIR=Path(__file__).resolve().parent
DEFAULT_CPU=Path("/Volumes/NVM/Tensor64-Private/working/b-7bk-lever8-v2-20261112-174528/MERGED_TICK_PRICE_INPUTS.json")


def read_abba(lever:int) -> dict:
    root=Path(f"/Volumes/NVM/Tensor64-Private/working/b-7bk-lever{lever}-abba-20261112")
    source=root/"ABBA_SUMMARY.json"
    d=json.loads(source.read_text())
    arms={r["run"]:r for r in d["runs"]}
    if set(arms)!={"A1","B1","B2","A2"} or any(
            r.get("token_count")!=128 or r.get("guards")!=255 or
            not r.get("full_crc_exact",r.get("crc_exact")) for r in arms.values()):
        raise ValueError(f"lever{lever} ABBA guard/parity/order incomplete")
    def average(key):
        return (arms[key+"1"]["ms_per_token"]+arms[key+"2"]["ms_per_token"])/2
    a,b=average("A"),average("B")
    info={}
    for key in ("pi_window_ticks","pi_wait_ticks","pi_bytes"):
        values=[]
        for arm in ("A1","A2","B1","B2"):
            lines=(root/arm/"telemetry.txt").read_text(errors="replace").splitlines()
            entry=next(x for x in lines if x.startswith("T64BENCH,G3_PROFILE_IO,"))
            from .ingest_tick_evidence import fields
            values.append(int(fields(entry)[key]))
        an=sum(values[:2])/2;bn=sum(values[2:])/2
        info[key.replace("_ticks","")+"_delta_ms_token" if key!="pi_bytes" else "pi_bytes_delta_total"]=(
            (bn-an)/128/TICKS_PER_MS if key!="pi_bytes" else bn-an)
    for key in ("model_ticks","total_ticks"):
        values=[]
        for arm in ("A1","A2","B1","B2"):
            lines=(root/arm/"telemetry.txt").read_text(errors="replace").splitlines()
            entry=next(x for x in lines if x.startswith("T64BENCH,G3_PROFILE_TOTAL,"))
            from .ingest_tick_evidence import fields
            values.append(int(fields(entry)[key]))
        info[key.replace("_ticks","")+"_delta_ms_token"]=(sum(values[2:])/2-sum(values[:2])/2)/128/TICKS_PER_MS
    return {"source":str(source),"control_ms":a,"variant_ms":b,
            "observed_delta_ms":b-a,
            "verified_128_t75_255_guards":True,"observed_components":info}


def replay_unsafe(graph,prices) -> float:
    zero=Quantity(0,"cp0_tick","UNPRICED-SENSITIVITY-NOT-ZERO",
                  "diagnostic zero placeholder; no physical service proof")
    padded=dict(prices)
    for e in graph.events:
        if e.service_ref is not None:padded.setdefault(e.id,zero)
    spans=replay(replace(graph,complete=True,omissions=()),{},event_prices=padded)
    return max(x.end for x in spans)/TICKS_PER_MS


def vsum_repredict(evidence:Path, rsp_evidence:Path | None = None) -> dict:
    graph=expand_all(compile_g3_reference(),overlap=True)
    catalog=price_graph(graph,**PROFILES)
    pre=catalog.prices
    if rsp_evidence is not None:
        pre,_,_ = price_new_services(graph,pre,"upper")
    measured,src=price_measured_cpu(graph,pre,evidence)
    rsp_note=None
    if rsp_evidence is not None:
        measured,rsp_note=apply_rsp_command_envelope(graph,measured,rsp_evidence)
    # Preserve the lever3 counterfactual's SAME baseline catalog and
    # ZERO-unpriced uncertainty; source from new CPU only two exact classes.
    first=[e for e in graph.events if e.id.endswith(".attention.value.first_invalidate")]
    second_inv=[e for e in graph.events if e.id.endswith(".attention.value.second_invalidate")]
    second_unpack=[e for e in graph.events if ".attention.value" in e.id and e.id.endswith(".unpack_second")]
    reduce=[e for e in graph.events if ".attention.value" in e.id and e.id.endswith(".reduce")]
    if [len(x) for x in (first,second_inv,second_unpack,reduce)] != [20,20,160,160]:
        raise ValueError("VSum source graph changed")
    if any(e.id not in measured for e in reduce):
        raise ValueError("missing verified measured reduce-class candidate")
    a=replay_unsafe(graph,measured)
    variant=dict(measured)
    zero=Quantity(0,"cp0_tick","REMOVED-BY-VSUM-NOT-PHYSICAL-ZERO",
                  "lever3.stage_vsum.patch_pipeline")
    for e in second_inv+second_unpack+reduce:variant[e.id]=zero
    b=replay_unsafe(graph,variant)
    return {
        "model_kind":"conditional source-structure sensitivity; RSP/SP DMA service and overlap unchanged and NOT verified",
        "model_off_ms":a,"model_on_ms":b,
        "predicted_delta_ms":b-a,
        "newly_exact_count_matched_cpu_classes":src["new_conditional_events"],
        "physical_device_variant_prices_measured":False,
        "rsp_inclusive_source_sha256":rsp_note["sha256"] if rsp_note else None,
        "rsp_256_token_fused_value_command_duration_measured":False,
    }


def main() -> None:
    import argparse
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument("--cpu-evidence",type=Path,default=DEFAULT_CPU)
    pa.add_argument("--rsp-command-evidence",type=Path,
                    help="baseline-only inclusive command-clock capture; no fused VSum B service measured")
    pa.add_argument("--ring3",type=Path,default=TICK_DIR/"lever8-ring3-cpu.jsonl")
    pa.add_argument("--ring4",type=Path,default=TICK_DIR/"lever8-ring4-cpu.jsonl")
    pa.add_argument("--out",type=Path,required=True)
    a=pa.parse_args()
    h3=read_abba(3);h7=read_abba(7)
    old={"lever3_vsum":-0.789952,"lever7_split_ring":2.793899}
    l3=vsum_repredict(a.cpu_evidence,a.rsp_command_evidence)
    fused_hypothesis=None
    if a.rsp_command_evidence is not None:
        rsp,_,rsp_validation=verified_command_sample(a.rsp_command_evidence)
        geom=shape_delta()
        if geom["value_commands_off"]!=320 or geom["value_commands_on"]!=160:
            raise ValueError("VSum fused-command geometry drift")
        missing=h3["observed_delta_ms"]-l3["predicted_delta_ms"]
        required_extra_per_fused=missing/geom["value_commands_on"]
        fused_hypothesis={
            "baseline_measured_value128_command_ms":rsp_validation["measured_inclusive_ms"]["V"],
            "fused_256_value_command_physically_measured":False,
            "source_geometry_value128_before":geom["value_commands_off"],
            "fused_256_value_commands_per_token":geom["value_commands_on"],
            "unexplained_variant_delta_ms_token":missing,
            "hypothetical_extra_ms_per_fused_256_command_if_only_cause":required_extra_per_fused,
            "hypothetical_required_fused_256_command_wall_ms_if_only_cause":
                2*rsp_validation["measured_inclusive_ms"]["V"]+required_extra_per_fused,
            "proven_delta_explained_by_baseline_only_rsp_command":0.0,
            "warning":"This is a required sensitivity under an ALL-miss-on-fused-command assumption, NOT a fitted physical service or causal finding.",
        }
    def cadence(p:Path):
        rows=[json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        picks=[x["cadence_ms"] for x in rows if x.get("scenario")=="ring_prefetch_fifo"
               and "cadence_ms" in x]
        if len(picks)!=1:raise ValueError(f"missing one ring cadence in {p}")
        return picks[0]
    r3,r4=cadence(a.ring3),cadence(a.ring4)
    ring_delta=r4-r3
    out={"schema":"g3-tick-physical-cpu-rsp-command-variant-repricing-v2",
         "physical_cpu_input":str(a.cpu_evidence),
         "physical_rsp_command_input":str(a.rsp_command_evidence) if a.rsp_command_evidence else None,
         "source_scope":"baseline ROM only",
         "lever3_vsum":{"physical_abba":h3,"frozen_prediction_ms":old["lever3_vsum"],
                        "frozen_prediction_error_ms":old["lever3_vsum"]-h3["observed_delta_ms"],
                        "cpu_overlay_conditional_model":l3,
                        "re_predicted_delta_ms":l3["predicted_delta_ms"],
                        "re_prediction_error_ms":l3["predicted_delta_ms"]-h3["observed_delta_ms"]},
         "lever7_split_ring":{"physical_abba":h7,
                        "frozen_prediction_ms":old["lever7_split_ring"],
                        "frozen_prediction_error_ms":old["lever7_split_ring"]-h7["observed_delta_ms"],
                        "cpu_overlay_conditional_model":{"ring3_ms":r3,"ring4_ms":r4,
                                                         "delta_ms":ring_delta,
                                                         "model_kind":"two-token conditional cadence, unpriced resource service zeroed"},
                        "re_predicted_delta_ms":ring_delta,
                        "re_prediction_error_ms":ring_delta-h7["observed_delta_ms"]},
         "rsp_256_fused_value_command_sample_available":False,
         "lever3_rsp_fused_command_required_sensitivity":fused_hypothesis,
         "rsp_command_time_explains_proven_lever3_miss_ms":0.0,
         "rsp_command_time_explains_proven_lever3_miss_reason":
             "The 32 physical samples are 128-byte ValueDot baseline, not fused 256-byte ValueDot B; cannot attribute the sign miss to measured RSP command deltas.",
         "certified":False,
         "limitations":["Two late-token baseline route stamps do not show lever7 B rear occupancy",
                        "CPU class aggregates are from baseline ROM, not variant-specific device service",
                        "RSP/SP DMA exclusive start/end and contention are missing",
                        "Never use observed ABBA wall residual as a service price",
                        "CPU timed brackets may contain IRQ preemption"],
         }
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:{"re_delta":out[k]["re_predicted_delta_ms"],
                         "error":out[k]["re_prediction_error_ms"],
                         "actual":out[k]["physical_abba"]["observed_delta_ms"]}
                      for k in ("lever3_vsum","lever7_split_ring")},sort_keys=True))


if __name__=="__main__": main()

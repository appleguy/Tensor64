#!/usr/bin/env python3
"""Re-evaluate accepted historical N64 PI/RSP captures and MoE overlap gates.

Read-only CPU numerical analysis. Physical records are archived captures,
NOT a new live N64 experiment and NOT full INT4 autoregressive inference.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import math
from experiments.t64_quality.moe_routing_diagnostics_v1 import probe_suite
from experiments.t64_quality.t64cs_hybrid import T64CSConfig,footprint_report
from experiments.t64_quality.audit_english_facts_capacity_PI_pareto_v1 import BASE,CANDIDATES

R=Path(__file__).resolve().parents[2]
P=(R/"docs/research_notes/2026-10-12_physical_g3_pi_rsp_compute_overlap_v1.json")
Q=(R/"docs/research_notes/2026-10-12_physical_g3_rsp_compute_overlap_summary_v1.json")
ACC=(R/"docs/research_notes/2026-10-12_physical_grouped_g3_optimized_pi_strict_acceptance_v1.json")
def check_capture():
    a=json.loads(P.read_text());b=json.loads(Q.read_text());c=json.loads(ACC.read_text())
    if not (
        a["status"]=="accepted_strict_local_schema" and a["sram_state"]=="DONE" and
        a["real_q16_rsp_vector_compute_concurrent_with_PI_verified"] is True and
        a["physical_cpu_rsp_inference_verified"] is False and
        a["native_generated_tokens_per_second_verified"] is False and
        a["source_g3_synthetic_weights"] is True and
        b["oracle_passed"] is True and
        b["real_RSP_INT4_GEMV_probed"] is False and
        b["not_simultaneously_G3_full_group_transfer"] is True and
        b["samples_count"]==len(b["samples"])>=5 and
        c["physical_pi_transfer_rate_decimal_MBps"]>11.5 and
        c["physical_pi_transfer_rate_decimal_MBps"]<12.2
    ):
        raise RuntimeError("physical evidence does not support narrow claim")
    for t in b["samples"]:
        if not (t["data_match"] and t["serialized_reference_ticks"]==t["pi_only_ticks"]+t["rsp_only_ticks"]
          and t["overlap_saved_ticks"]==t["serialized_reference_ticks"]-t["concurrent_wall_ticks"]
          and t["concurrent_wall_ticks"]<=t["serialized_reference_ticks"]):
            raise RuntimeError("archived Q16 sample not internally consistent")
    pi_rate=a["physical_pi_bytes_total"]*a["ticks_per_second"]/a["physical_pi_ticks_total"]
    if abs(pi_rate/1e6-a["physical_pi_transfer_rate_decimal_MBps"])>.005:
        raise RuntimeError("archived PI ticks/bytes do not agree")
    return dict(measured_PI_bytes_per_second=pi_rate,
       physical_rSP_q16_vector_overlap_measured=True,
       median_q16_over_serial=b["median_concurrent_over_serial"],
       concurrent_q16_simultaneous_fullgroup_G3=False,
       q16_test_dma_bytes=16384,q16_rsp_vector_transforms=1024,
       physical_INT4_full_autoregressive_decoding_measured=False,
       source_capture_paths=[str(p.relative_to(R)) for p in (P,Q,ACC)],
       source_capture_file_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in (P,Q,ACC)})
def model_gates(pi_bytes_s):
    rows=[]
    for name,delta in CANDIDATES.items():
        cfg=T64CSConfig(**dict(BASE,**delta))
        report=footprint_report(cfg)
        pi=1000*report["pi_stream"]["bytes_per_token"]/pi_bytes_s
        gemv=report["compute"]["rsp_gemv_ms"]
        cpu=report["compute"]["cpu_overhead_ms_current_kernels"]
        compute=gemv+cpu
        for target in (1.0,1.5):
            deadline=1000/target
            serial=pi+compute
            lower=max(pi,compute)
            possible=lower<=deadline
            fractional= (max(0,serial-deadline)/min(pi,compute)) if min(pi,compute)>0 else 0
            rows.append(dict(name=name,effective_steps=cfg.n_steps,
                target_tokens_per_second=target,
                measured_PI_rate_only_derived_ms=round(pi,4),
                modeled_rsp_INT4_GEMV_ms=round(gemv,4),
                modeled_CPU_overhead_ms=round(cpu,4),
                modeled_compute_path_total_ms=round(compute,4),
                optimistic_perfect_overlap_lower_bound_ms=round(lower,4),
                pessimistic_no_overlap_upper_bound_ms=round(serial,4),
                minimum_overlap_fraction_if_model_exact=round(fractional,5),
                feasible_if_perfect_overlap_and_model_exact=possible,
                modeled_partial_RDRAM_bytes=sum(report["rdram"][key] for key in
                  ("resident_weights_bytes","core_stream_double_buffer_bytes",
                   "kv_bytes_ctx256","expert_double_buffer_bytes")),
                caveat="CPU/RSP estimates and model weights unverified physically; actual expert fetch irregularity excluded"))
    return rows
def create_report():
    cap=check_capture()
    return dict(schema="t64-existing-n64-physical-Q16-overlap-vs-MoE-admission-v1",
     only_archived_n64_captures_reanalyzed=True,training_performed=False,
     live_hardware_N64_accessed=False,actual_14MBps_PI_achieved=False,
     RSP_INT4_GEMV_full_decoder_verified=False,
     no_persona_or_programming_training=True,
     physical_capture=cap,
     hardware_model_overlap_scenarios=model_gates(cap["measured_PI_bytes_per_second"]),
     synthetic_router_probe=probe_suite(seed=1996),
     important_caveat="Do not scale the physical 16KiB Q16 task overlap ratio to multi-MB INT4 decoder. CPU overhead and SD expert fetch/latency may dominate.")
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    if a.out.exists() or a.out.is_symlink():raise FileExistsError(a.out)
    r=create_report()
    for z in r["hardware_model_overlap_scenarios"]:
        if z["target_tokens_per_second"]==1.5 and z["name"] in (
            "M32_Top2_E256","M32_Top2_E128","G8_2groups_2layers_3passes",
            "AS18_4plus5_FFN1408","G11_2groups_3layers_2passes"):
            print("OVERLAP_GATE",z["name"],"pi_ms",z["measured_PI_rate_only_derived_ms"],
                "compute_ms",z["modeled_compute_path_total_ms"],
                "required_overlap",z["minimum_overlap_fraction_if_model_exact"],
                "even_ideal_possible",z["feasible_if_perfect_overlap_and_model_exact"],flush=True)
    for z in r["synthetic_router_probe"]["scenarios"]:
        if z["experts"]==32 and z["topk"]==2 and z["capacity_factor"]==1.5:
            print("ROUTING_E32K2",z["scenario"],"drops",z["dropped_fraction"],
             "loadCV",z["expert_load_cv"],"reuse",z["synthetic_next_token_topk_reuse"],flush=True)
    with a.out.open("x",encoding="utf8") as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
    print("READ_ONLY_REPORT",a.out,flush=True)
if __name__=="__main__":main()

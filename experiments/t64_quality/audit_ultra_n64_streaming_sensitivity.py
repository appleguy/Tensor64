#!/usr/bin/env python3
"""Analytical N64 RDRAM + PI sensitivity against verified physical ROM primitive.

This is NOT a hardware decoder benchmark. Device-independent analytical bound.
Compare physically captured 5.26 MB/s segmented ROM primitive with
unverified optimized PI pipeline assumption of 11.7 MB/s. Include a
provisional runtime+GUI+DMA+safety reserve from previously audited Q1 ledger.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from experiments.t64_quality.t64cs_hybrid import T64CSConfig,footprint_report

REPO=Path(__file__).resolve().parents[2]
PHYSICAL=REPO/"docs/research_notes/2026-10-11_sc64_pi_large_physical_attributed.json"
RESERVE=REPO/"docs/research_notes/2026-10-11_hybrid_256_itemized_frontier.json"
CAP=8*1024*1024

CONFIGS={
"A2_resident_shared_4x3":dict(n_groups=1,n_physical_layers=4,loops=3,core_resident=True,
                              shared_ffn_hidden=1408),
"G1_3x2x2_ffn1408":dict(n_groups=3,n_physical_layers=2,loops=2,
                         core_resident=False,shared_ffn_hidden=1408),
"G2_3x2x2_ffn1792":dict(n_groups=3,n_physical_layers=2,loops=2,
                         core_resident=False,shared_ffn_hidden=1792),
"G3_2x2x3_ffn2304":dict(n_groups=2,n_physical_layers=2,loops=3,
                         core_resident=False,shared_ffn_hidden=2304),
"G4_3x2x2_d640_ffn1536":dict(n_groups=3,n_physical_layers=2,loops=2,
                         core_resident=False,d_model=640,n_heads=10,shared_ffn_hidden=1536),
"G5_2x2x2_ffn2304":dict(n_groups=2,n_physical_layers=2,loops=2,
                         core_resident=False,shared_ffn_hidden=2304),
"G6_3x2x2_ffn2304":dict(n_groups=3,n_physical_layers=2,loops=2,
                         core_resident=False,shared_ffn_hidden=2304),
}
def evaluate(physical:dict,reserve:dict)->dict:
 if physical.get("classification")!="PHYSICAL_PI_LARGE_VERIFIED_ROM_ATTRIBUTION_SEGMENTED_STREAMING_PRIMITIVE":
    raise ValueError("incompatible physical transfer profile")
 rates=[float(e["rate_decimal_MBps"]) for e in physical["results"].values() if int(e["samples"])>=6]
 if len(rates)<2:raise ValueError("insufficient physically verified transfer sizes")
 reference=float(physical["results"]["262144"]["rate_decimal_MBps"])*1e6
 projected=11.7e6
 if reference<=0 or projected<=reference:raise ValueError("physical/projection speed mismatch")
 proxy=reserve["runtime_proxy_bytes"]
 required={"activations_proxy","rdram_dma_staging_hypothesis","rdram_sd_fallback_staging_hypothesis",
           "single_text_framebuffer_proxy","stack_and_heap_proxy","static_elf_proxy",
           "tokenizer_index_proxy","unallocated_safety_headroom"}
 if not required.issubset(proxy):raise ValueError("runtime/safety reserve ledger incomplete")
 alloc=sum(proxy[k] for k in required)
 rows=[]
 for name,overrides in CONFIGS.items():
    conf=T64CSConfig(**{**dict(
        d_model=512,n_heads=8,n_kv_heads=2,head_dim=64,
        kv_share_loops=True,use_moe=False,use_engram=False
    ),**overrides})
    f=footprint_report(conf,ctx=256)
    rdram=f["rdram"]
    accounted=sum(rdram[x] for x in (
        "resident_weights_bytes","core_stream_double_buffer_bytes",
        "kv_bytes_ctx256","expert_double_buffer_bytes"
    ))
    traffic=f["pi_stream"]["bytes_per_token"]
    headroom=CAP-accounted
    rows.append({
       "model":name,"physical_layers_distinct":conf.n_groups*conf.n_physical_layers,
       "effective_recurrent_steps":conf.n_steps,
       "modelled_sc64_sdram_bytes_NOT_rom":f["cart_sdram_bytes"],
       "streamed_bytes_per_token_analytical":traffic,
       "rdram_model_only_used_bytes":accounted,
       "rdram_model_only_headroom_bytes":headroom,
       "provisional_runtime_GUI_DMA_safety_reserve_bytes":alloc,
       "headroom_after_provisional_reserve_bytes":headroom-alloc,
       "fits_8MiB_with_provisional_reserve":headroom>=alloc,
       "measured_primitive_ROM_bandwidth_only_ceiling_tok_s":round(reference/traffic,4),
       "projected_optimized_ROM_bandwidth_only_ceiling_tok_s":round(projected/traffic,4),
       "original_optimistic_CPU_RSP_PI_cost_model_tok_s":f["compute"]["est_tok_s_current_kernels"],
       "native_decoder_measured":False
    })
 return {
   "schema":"t64-n64-grouped-streaming-sensitivity-v1",
   "read_only_analysis":True,"physical_evidence_path":str(PHYSICAL.relative_to(REPO)),
   "physical_profile":physical["profile"],
   "physical_rom_262144B_transfer_rate_decimal_MBps":reference/1e6,
   "projected_optimized_transfer_rate_decimal_MBps":projected/1e6,
   "rate_caveats":[
       "5.26 MB/s is an attributed but non-optimal primitive, NOT a universal ROM speed cap",
       "11.7 MB/s is a pipeline assumption from cost model, NOT physically verified for this grouped decoder",
       "Both bus-rate ceilings ignore CPU/RSP, cache invalidation, PI command and SD contention",
       "Q1 runtime proxy may overlap model-accounted buffers; no native hybrid linker high-water measurement",
       "Modeled SC64 SDRAM is NOT independently audited 64 MiB ROM image",
       "Results NOT generated tokens/sec measured on a real N64",
       "Cache/retrieval and quantization pack verification needed"
   ],
   "provisional_runtime_reserve":proxy,
   "total_provisional_runtime_reserve_bytes":alloc,
   "items":rows
 }
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--output",type=Path,required=True)
 a=p.parse_args()
 if a.output.exists() or a.output.is_symlink():raise SystemExit("create-only output exists")
 obj=evaluate(json.loads(PHYSICAL.read_text()),json.loads(RESERVE.read_text()))
 with a.output.open("x") as f:json.dump(obj,f,indent=2,sort_keys=True);f.write("\n")
 for r in obj["items"]:
    print(r["model"],"headroomAfterReserveMiB",round(r["headroom_after_provisional_reserve_bytes"]/1048576,2),
          "physicalROMtrafficOnly",r["measured_primitive_ROM_bandwidth_only_ceiling_tok_s"],
          "optimizedROMtrafficOnly",r["projected_optimized_ROM_bandwidth_only_ceiling_tok_s"],flush=True)
if __name__=="__main__":main()

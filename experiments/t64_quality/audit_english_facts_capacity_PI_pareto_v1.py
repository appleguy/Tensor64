#!/usr/bin/env python3
"""Read-only hardware-aware larger-capacity model Pareto for English/facts.

Instantiates untrained model architectures on CPU solely to obtain exact
parameter counts. All N64 speed/ROM/RDRAM numbers are analytical upper bounds;
they are NOT full-decoder measurements. No GPU training, persona or code data.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import torch
from experiments.t64_quality.t64cs_hybrid import T64CSConfig,T64CSHybrid,footprint_report

BASE=dict(vocab_size=8192,d_model=512,n_heads=8,n_kv_heads=2,head_dim=64,
          n_groups=2,n_physical_layers=2,loops=3,shared_ffn_hidden=1792,
          core_resident=False,kv_share_loops=True,use_moe=False,use_engram=False,
          max_seq_len=512)
CANDIDATES={
 "G8_2groups_2layers_3passes":{},
 "G11_2groups_3layers_2passes":dict(n_physical_layers=3,loops=2),
 "AS18_4plus5_FFN1792":dict(loops=5,loops_per_group=(4,5)),
 "AS18_4plus5_FFN1408":dict(loops=5,loops_per_group=(4,5),shared_ffn_hidden=1408),
 "AS18_4plus5_FFN1280":dict(loops=5,loops_per_group=(4,5),shared_ffn_hidden=1280),
 "M16_Top2_E256":dict(shared_ffn_hidden=384,use_moe=True,num_experts=16,expert_ffn_hidden=256,top_k=2,route_mode="per_layer"),
 "M32_Top2_E256":dict(shared_ffn_hidden=384,use_moe=True,num_experts=32,expert_ffn_hidden=256,top_k=2,route_mode="per_layer"),
 "M32_Top2_E128":dict(shared_ffn_hidden=384,use_moe=True,num_experts=32,expert_ffn_hidden=128,top_k=2,route_mode="per_layer"),
 "M8_Top1_E512":dict(shared_ffn_hidden=384,use_moe=True,num_experts=8,expert_ffn_hidden=512,top_k=1,route_mode="per_layer"),
 "D640_FFN2304":dict(d_model=640,n_heads=10,shared_ffn_hidden=2304),
 "D768_FFN2304":dict(d_model=768,n_heads=12,shared_ffn_hidden=2304),
 "E131k_dim32_hashed":dict(use_engram=True,engram_slots=131071,engram_dim=32),
 "GQA_KV1":dict(n_kv_heads=1),
}
def evaluate():
 data=[]
 torch.set_num_threads(3)
 for name,kwargs in CANDIDATES.items():
  cfg=T64CSConfig(**dict(BASE,**kwargs))
  report=footprint_report(cfg)
  model=T64CSHybrid(cfg)
  pcount=sum(p.numel() for p in model.parameters())
  del model
  internal=report["rdram"]
  lower_bound=sum(internal[x] for x in (
    "resident_weights_bytes","core_stream_double_buffer_bytes",
    "kv_bytes_ctx256","expert_double_buffer_bytes"))
  # ROM and bus idealized only; no physical random-read/cache/activation stacks.
  stream=report["pi_stream"]["bytes_per_token"]
  row=dict(name=name,
           n_distinct_layers=cfg.n_groups*cfg.n_physical_layers,
           effective_steps=cfg.n_steps,
           trained_parameter_count=int(pcount),
           modeled_cartridge_bytes=report["cart_sdram_bytes"],
           modeled_external_engram_bytes=report["microsd"]["engram_bytes"],
           modeled_PI_bytes_per_token=int(stream),
           ideal_PI_only_tok_per_sec_at_measured_11980890Bps=round(11980890/stream,5),
           modeled_current_kernel_tok_per_sec=round(report["compute"]["est_tok_s_current_kernels"],5),
           hot_kv_ctx256_bytes=internal["kv_bytes_ctx256"],
           modelled_RDRAM_minimum_partial_bytes=lower_bound,
           ROM_flat64MB_capacity_screen=report["cart_sdram_bytes"]<=64_000_000,
           partial_RDRAM_8MiB_capacity_screen=lower_bound<=8*1024*1024,
           expert_loads_per_generated_token=report["pi_stream"]["expert_loads_per_token"],
           caution="No inference kernels, full RDRAM high-water, SD fetch timing, or measured model quality.")
  data.append(row)
  print("ARCH",name,pcount,"PI_bytes",stream,"kv256",internal["kv_bytes_ctx256"],
        "partialRAM",lower_bound,"bus_only_tps",row["ideal_PI_only_tok_per_sec_at_measured_11980890Bps"],flush=True)
 return {"schema":"t64-english-facts-capacity-native-N64-PI-Pareto-v1",
         "training_performed":False,"hardware_real_decoder_benchmarked":False,
         "source_model":"T64CSHybrid footprint_report, exact torch CPU parameter count",
         "pi_measured_bytes_per_second_anchor":11980890,
         "model_training_tokenizer":"frozen8192",
         "resident_hot_KV_ctx":256,
         "PI_rate_14MBps_claim_unverified":True,
         "source_geometry_asdict_for_baseline":asdict(T64CSConfig(**BASE)),
         "candidates":data}
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--out",type=Path,required=True)
 a=ap.parse_args()
 if a.out.exists() or a.out.is_symlink():raise FileExistsError(a.out)
 report=evaluate()
 with a.out.open("x") as f:json.dump(report,f,sort_keys=True,indent=2);f.write("\n")
if __name__=="__main__":main()

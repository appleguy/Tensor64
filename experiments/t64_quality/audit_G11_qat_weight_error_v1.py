#!/usr/bin/env python3
"""Read-only CPU audit of INT4 tile quantization distortions by G11 tensor.

This is parameter-error diagnostic, NOT a causal NLL study or deployed RSP
comparison. Same final checkpoints as locked English-v4 paired QAT audit.
No new training, no CUDA, no checkpoint mutations.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import torch
from experiments.t64_quality.model import fake_quantize_tile_int4

BASE=Path(r"T:\z-scratch\t64q1\runs")
SOURCES={
 "historical_G11":(BASE/"overnight_streamed_group_sections_20261012_v4"/"study80k_G11_2groups3layers2passes_f1792"/"final.pt",
                 "972e0eee7fd2e9eac2cf3ddb4a713c622bb542fbfa9b70973400ab0163406322"),
 "persona_free_v8_SFT2000":(BASE/"persona_free_existing_assistant_SFT_20261013_v8"/"study2000"/"final.pt",
                           "14f71b3a26eb7adb78c7f6c0b97ee819c3bfec0017cb9c76518d21c246418c09")
}
def sha(p):
 h=sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
 return h.hexdigest()
def group_for(name):
 if name=="embedding.weight":return "tied_input_embedding_and_output_head"
 if ".attn." in name:return "attention_qkv_or_output"
 if ".shared_ffn." in name:return "shared_dense_ffn"
 if "routers" in name:return "unquantized_router"
 if "step_embed" in name:return "unquantized_step_embedding"
 return "other"
def audit_checkpoint(path,digest):
 if sha(path)!=digest:raise RuntimeError("checkpoint SHA mismatch")
 ck=torch.load(path,map_location="cpu",weights_only=True)
 weights=ck["model_state_dict"]
 totals=defaultdict(lambda:dict(tensors=0,params=0,weight_energy=0.,error_energy=0.))
 entries=[]
 torch.set_num_threads(3)
 for name,w in weights.items():
  if not torch.is_tensor(w) or w.ndim!=2 or name.startswith("rope."):
   continue
  group=group_for(name)
  # QAT model path is embedding + attention + shared FFN only for
  # non-MoE/non-Engram frozen G11; router and step embeddings stay float.
  if group not in ("tied_input_embedding_and_output_head","attention_qkv_or_output","shared_dense_ffn"):
   continue
  if w.shape[0]%8 or w.shape[1]%64:
   raise RuntimeError("unexpected 8x64 tile geometry in "+name)
  src=w.detach().float().contiguous()
  with torch.inference_mode():
   q=fake_quantize_tile_int4(src)
   er=(q-src)
   err=float(er.square().sum())
   eng=float(src.square().sum())
  r=totals[group];r["tensors"]+=1;r["params"]+=src.numel()
  r["weight_energy"]+=eng;r["error_energy"]+=err
  entries.append({"tensor":name,"shape":list(src.shape),"parameter_count":src.numel(),
                  "normalized_quantization_MSE":round(err/max(eng,1e-20),10),
                  "weight_rms":round((eng/src.numel())**.5,9),
                  "quant_error_rms":round((err/src.numel())**.5,9)})
 groups={}
 for k,r in totals.items():
  groups[k]=dict(tensors=r["tensors"],params=r["params"],
                 normalized_MSE=round(r["error_energy"]/max(r["weight_energy"],1e-20),9),
                 RMS_relative_quant_error=round((r["error_energy"]/max(r["weight_energy"],1e-20))**.5,6))
 return dict(checkpoint_sha256=digest,architecture=ck["arch_config"],
             quantized_categories=groups,tensors=entries,
             quantized_parameter_count=sum(v["params"] for v in groups.values()))
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--out",type=Path,required=True)
 a=ap.parse_args()
 if a.out.exists() or a.out.is_symlink():raise FileExistsError(a.out)
 results={}
 for name,(p,digest) in SOURCES.items():
  result=audit_checkpoint(p,digest)
  results[name]=result
  print("MODEL",name,"quantized_params",result["quantized_parameter_count"],flush=True)
  for k,g in sorted(result["quantized_categories"].items()):
   print("WEIGHT_QAT",k,"nmse",g["normalized_MSE"],"RMS",g["RMS_relative_quant_error"],flush=True)
 report=dict(schema="t64-historical-G11-INT4-tile-error-by-matrix-v1",
   source_checkpoints=results,training_performed=False,GPU_used=False,
   no_persona_training_performed=True,
   code_modules_or_frozen_training_data_modified=False,
   all_results_weight_matrix_errors_only=True,
   QAT_loss_penalty_heldout_measured_separately=True,
   not_a_full_native_N64_activation_or_KV_quantization_model=True)
 with a.out.open("x") as f:json.dump(report,f,indent=2,sort_keys=True);f.write("\n")
if __name__=="__main__":main()

#!/usr/bin/env python3
"""Tied embedding/output head vs core INT4 causal read-only CPU evaluation.
No source or model modifications, training, CUDA or inference-service changes.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import torch
import torch.nn.functional as F
import experiments.t64_quality.t64cs_hybrid as H
from experiments.t64_quality.document_masked_sampler_v2 import DocumentMaskedSamplerV2
R=Path(r"T:\z-scratch\t64q1")
DATA=R/"data_sft_english_ef128_disjoint_v4"
SOURCES={
 "historical_G11":("overnight_streamed_group_sections_20261012_v4/study80k_G11_2groups3layers2passes_f1792","972e0eee7fd2e9eac2cf3ddb4a713c622bb542fbfa9b70973400ab0163406322"),
 "persona_free_SFT2000":("persona_free_existing_assistant_SFT_20261013_v8/study2000","14f71b3a26eb7adb78c7f6c0b97ee819c3bfec0017cb9c76518d21c246418c09"),
}
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(4<<20),b""):h.update(b)
 return h.hexdigest()
def mode_quantizer(mode,orig):
 def select(w):
  head=tuple(w.shape)==(8192,512)
  if mode=="head_FP_core_INT4" and head:return w
  if mode=="head_INT4_core_FP" and not head:return w
  return orig(w)
 return select
def evaluate(n_batches):
 assert 2<=n_batches<=16
 assert sha(DATA/"build_manifest.json")=="a6f3c769fbbad19aa33ee77d3133d603df90b174f5f669a38a2c54a1dc407163"
 torch.set_num_threads(3)
 val=DocumentMaskedSamplerV2(DATA,"val",128,{"dialogue":1.},seed=2026,vocab_size=8192)
 batches=[val.batch(8,torch.device("cpu")) for _ in range(n_batches)]
 result={}
 original=H.fake_quantize_tile_int4
 for name,(run,digest) in SOURCES.items():
  p=R/"runs"/run/"final.pt"
  assert sha(p)==digest
  ck=torch.load(p,map_location="cpu",weights_only=True)
  cfg=H.T64CSConfig(**ck["arch_config"])
  assert (cfg.d_model,cfg.vocab_size,cfg.use_moe,cfg.use_engram)==(512,8192,False,False)
  model=H.T64CSHybrid(cfg).eval()
  model.load_state_dict(ck["model_state_dict"],strict=True)
  scores={}
  try:
   for mode in ("all_FP","head_INT4_core_FP","head_FP_core_INT4","all_INT4"):
    H.fake_quantize_tile_int4=original if mode in ("all_FP","all_INT4") else mode_quantizer(mode,original)
    model.enable_qat(mode!="all_FP")
    numer=0.;denom=0
    with torch.inference_mode():
     for x,y,left,n in batches:
      logits,_=model(x,left_ctx=left)
      numer+=float(F.cross_entropy(logits.float().flatten(0,1),y.flatten(),ignore_index=-100,reduction="sum"))
      denom+=n
    scores[mode]=round(numer/denom,6)
    print("QAT_CAUSAL",name,mode,scores[mode],"n",denom,flush=True)
  finally:
   H.fake_quantize_tile_int4=original
  scores["full_INT4_minus_FP"]=round(scores["all_INT4"]-scores["all_FP"],6)
  scores["tied_head_INT4_alone_minus_FP"]=round(scores["head_INT4_core_FP"]-scores["all_FP"],6)
  scores["core_INT4_alone_minus_FP"]=round(scores["head_FP_core_INT4"]-scores["all_FP"],6)
  result[name]=dict(checkpoint_sha256=digest,scores=scores)
 return dict(schema="t64-head-core-INT4-frozen-checkpoint-causal-ablation-v1",
   CPU_readonly=True,training_performed=False,GPU_used=False,
   same_validation_batches=True,validation_seed=2026,contexts=8*n_batches,
   assistant_target_tokens=sum(t[3] for t in batches),
   exact_document_disjoint_v4=True,semantic_near_duplicate_clearance=False,
   head_includes_tied_input_embedding_and_output_projection=True,
   KV_INT8_and_activation_INT16_not_simulated=True,
   results=result)
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,required=True)
 ap.add_argument("--batches",type=int,default=4);a=ap.parse_args()
 if a.out.exists():raise FileExistsError(a.out)
 r=evaluate(a.batches)
 with a.out.open("x") as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 print("SAVED",a.out,flush=True)
if __name__=="__main__":main()

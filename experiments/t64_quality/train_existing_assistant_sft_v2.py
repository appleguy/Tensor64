#!/usr/bin/env python3
"""Pure general-assistant, no-persona native WRX80 CUDA masked SFT.

An opt-in experiment: separate create-only output, no generated persona text,
all gradients on existing assistant spans, preexisting G11 model weights,
validation on hash-disjoint unseen documents. No source/checkpoint overwrite.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from experiments.t64_quality.document_masked_sampler_v2 import (
    DocumentMaskedSamplerV2,masked_next_token_nll)
from experiments.t64_quality.t64cs_hybrid import T64CSConfig,T64CSHybrid,bf16_autocast
from experiments.t64_quality.train_t64cs import atomic_save,lr_at

def sha(p:Path):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for x in iter(lambda:f.read(4*1024*1024),b""):h.update(x)
 return h.hexdigest()
@torch.no_grad()
def evaluate(model,sampler,device,n_batches:int,batch_size:int):
 model.eval()
 total=0.; count=0
 for _ in range(n_batches):
  x,y,left,_=sampler.batch(batch_size,device)
  with bf16_autocast(device):
   logits,_=model(x,left_ctx=left)
  mask=int((y!=-100).sum().item())
  total+=float(masked_next_token_nll(logits,y))*mask
  count+=mask
 model.train()
 return total/count,count
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--data-root",type=Path,required=True)
 ap.add_argument("--pretrained-checkpoint",type=Path,required=True)
 ap.add_argument("--pretrained-sha256",required=True)
 ap.add_argument("--output",type=Path,required=True)
 ap.add_argument("--steps",type=int,default=48)
 ap.add_argument("--batch-size",type=int,default=8)
 ap.add_argument("--seq-len",type=int,default=128)
 ap.add_argument("--grad-accum",type=int,default=2)
 ap.add_argument("--lr",type=float,default=0.0001)
 ap.add_argument("--qat-start-frac",type=float,default=.75)
 ap.add_argument("--seed",type=int,default=1996)
 args=ap.parse_args()
 if sys.platform!="win32" or not torch.cuda.is_available():
  raise RuntimeError("native WRX80 Windows CUDA only")
 if (not 8<=args.steps<=20000 or not 1<=args.batch_size<=16 or
     not 32<=args.seq_len<=256 or not 1<=args.grad_accum<=8 or
     not .25<=args.qat_start_frac<=.9):
  raise ValueError("bounded SFT training parameters violated")
 if args.output.exists() or args.output.is_symlink():
  raise FileExistsError("create-only output already occupied")
 if (args.pretrained_checkpoint.is_symlink() or
     sha(args.pretrained_checkpoint)!=args.pretrained_sha256):
  raise RuntimeError("pretrained checkpoint SHA changed")
 manifest=args.data_root/"build_manifest.json"
 if not manifest.is_file():raise RuntimeError("frozen corpus manifest unavailable")
 d=json.loads(manifest.read_text())
 if (d.get("schema")!="t64-private-document-disjoint-corpus-v2" or
     d.get("near_duplicate_or_source_family_overlap_certified") is not False or
     d.get("training_tokenizer_changed") is not False):
  raise RuntimeError("incorrect v2 corpus provenance")
 for name,meta in d["files"].items():
  p=args.data_root/name
  if p.is_symlink() or not p.is_file() or sha(p)!=meta["sha256"]:
   raise RuntimeError("v2 document/mask SHA mismatch: "+name)
 if (d["docs_by_family_split"].get("dialogue:train",0)<100000 or
     d["docs_by_family_split"].get("dialogue:val",0)<1000 or
     d["token_counts"].get("dialogue:train",0)<10000000):
  raise RuntimeError("insufficient existing non-persona assistant training data")
 # No --mix persona option, no synthesized persona-bin or original 25M
 # Alpaca random-window source are permitted anywhere in this trainer.
 random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
 torch.cuda.manual_seed_all(args.seed)
 device=torch.device("cuda")
 ck=torch.load(args.pretrained_checkpoint,map_location="cpu",weights_only=True)
 if ck.get("step")!=80000 or ck.get("qat_enabled") is not True:
  raise RuntimeError("pretraining checkpoint must be completed at 80k QAT")
 cfg=T64CSConfig(**ck["arch_config"])
 if cfg.use_moe or cfg.use_engram or cfg.vocab_size!=8192:
  raise RuntimeError("first SFT experiment expects pinned dense G11 with frozen 8k tokenizer")
 model=T64CSHybrid(cfg).to(device)
 model.load_state_dict(ck["model_state_dict"],strict=True)
 model.enable_qat(False)
 opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01,
                      betas=(.9,.95),fused=True)
 train=DocumentMaskedSamplerV2(args.data_root,"train",args.seq_len,
             {"dialogue":1.0},seed=args.seed,vocab_size=cfg.vocab_size)
 val=DocumentMaskedSamplerV2(args.data_root,"val",args.seq_len,
             {"dialogue":1.0},seed=2026,vocab_size=cfg.vocab_size)
 output=args.output
 output.mkdir(parents=True,exist_ok=False)
 report={"schema":"t64-existing-assistant-only-SFT-CUDA-v2","state":"RUNNING",
         "data_manifest_sha256":sha(manifest),"init_checkpoint_sha256":args.pretrained_sha256,
         "training_host":"native Windows CUDA","train_persona_bin":False,
         "persona_training_share":0.0,"prior_checkpoint_historical_persona_share":0.02,
         "no_assistant_data_generated":True,
         "assistant_only_masked_labels":True,"train_doc_boundaries":True,
         "steps_target":args.steps,"qat_start_frac":args.qat_start_frac,
         "args":vars(args),"validation_doc_hash_disjoint":True,
         "full_external_source_provenance_certified":False}
 report["args"]={k:str(v) for k,v in vars(args).items()}
 (output/"receipt.json").write_text(json.dumps(report,indent=2))
 def emit(row):
  with (output/"events.jsonl").open("a") as f:
   f.write(json.dumps(row,sort_keys=True)+"\n")
 baseline,bc=evaluate(model,val,device,8,4)
 emit({"event":"BASELINE_EVAL","nll":baseline,"assistant_targets":bc})
 total_supervised=0
 total_context=0
 t0=time.time()
 for step in range(1,args.steps+1):
  if step>int(args.steps*args.qat_start_frac):
   model.enable_qat(True)
  opt.zero_grad(set_to_none=True)
  step_masked=0
  for _ in range(args.grad_accum):
   x,y,left,n=train.batch(args.batch_size,device)
   with bf16_autocast(device):
    logits,_=model(x,left_ctx=left)
   loss=masked_next_token_nll(logits,y)
   (loss/args.grad_accum).backward()
   step_masked+=n
  torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
  lr=lr_at(step-1,args.steps,max(4,args.steps//10),args.lr,args.lr*.1)
  for g in opt.param_groups:g["lr"]=lr
  opt.step()
  total_supervised+=step_masked
  total_context+=args.batch_size*args.seq_len*args.grad_accum
  if step in (1,args.steps) or step%max(10,args.steps//8)==0:
   event={"event":"TRAIN_PROGRESS","step":step,"qat":model.qat_enabled,
      "masked_loss":round(float(loss.detach()),5),
      "supervised_tokens_seen":total_supervised,
      "context_tokens_seen":total_context,"elapsed_s":round(time.time()-t0,1)}
   if step==args.steps or step%max(48,args.steps//4)==0:
    xloss,cc=evaluate(model,val,device,8,4)
    event.update(heldout_assistant_nll=round(xloss,6),heldout_targets=cc)
   emit(event);print(json.dumps(event),flush=True)
 model.enable_qat(True)
 final,ct=evaluate(model,val,device,16,4)
 model.eval()
 checkpoint=output/"final.pt"
 atomic_save({"arch_config":ck["arch_config"],"model_state_dict":model.state_dict(),
              "qat_enabled":True,"steps":args.steps,
              "supervised_tokens_seen":total_supervised,
              "base_checkpoint_sha256":args.pretrained_sha256},checkpoint)
 report.update(state="COMPLETE",train_supervised_tokens=total_supervised,
               context_tokens_seen=total_context,baseline_heldout_nll=baseline,
               final_heldout_nll=final,final_eval_targets=ct,
               final_checkpoint_sha256=sha(checkpoint),
               elapsed_s=round(time.time()-t0,1))
 (output/"receipt.json").write_text(json.dumps(report,indent=2,sort_keys=True))
 print("ASSISTANT_ONLY_SFT_COMPLETE",report["final_heldout_nll"],checkpoint,flush=True)
if __name__=="__main__":main()

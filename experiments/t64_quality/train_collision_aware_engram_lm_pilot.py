#!/usr/bin/env python3
"""Isolated same-token-budget 3-arm true-language-model Engram pilot.

No modifications to canonical trainer or old checkpoints. Frozen source files
are SHA-pinned and training is owner-authorized private personal research.
Heldout Pan Docs (source-family not in declared mix, full web overlap unproven)
is evaluated only after training. Exact-key hash admission uses TRAIN bytes only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.collision_aware_engram import ExactKeyEngram
from experiments.t64_quality.train_t64cs import MixtureSampler, lr_at
from experiments.t64_quality.eval_persona_quality import load_tokenizer
from experiments.t64_quality.eval_ultra_pandocs_external_holdout import pinned_docs, evaluate as evaluate_external
from experiments.t64_quality.ultra_architecture_sweep import DEFAULT_QUEUE, sha

DATA_DIR=Path("/Volumes/NVM/Tensor64-Private/working/t64q1/data_nr")
REFERENCE_PERSONA=Path("/Volumes/NVM/Tensor64-Private/working/t64q1/sweeps/architecture_v1_20261011/canary_A2_recur3_shared/train_persona.bin")
ARMS=("none","hashed","exact")
CFG=dict(d_model=128,n_heads=2,n_kv_heads=1,head_dim=64,
         n_physical_layers=2,loops=2,shared_ffn_hidden=256,
         core_resident=True,kv_share_loops=True,
         use_moe=False,engram_slots=8191,engram_dim=32)

def check_source_pins(queue):
    for name in ("train_fineweb.bin","train_tinystories.bin","train_instruct.bin",
                 "val_fineweb.bin","val_tinystories.bin","val_instruct.bin",
                 "tokenizer/tokenizer.json"):
        p=DATA_DIR/name
        if p.is_symlink() or not p.is_file() or sha(p)!=queue["source_data_pins"][name]["sha256"]:
            raise RuntimeError("training source integrity failed: "+name)
    if REFERENCE_PERSONA.is_symlink() or not REFERENCE_PERSONA.is_file() or (
        sha(REFERENCE_PERSONA)!=queue["reference_persona_bin"]["sha256"]
    ):
        raise RuntimeError("frozen persona source integrity failed")
    return {n:queue["source_data_pins"][n]["sha256"] for n in queue["source_data_pins"]}

def admission_grams(seed,per_family=15000):
    """Deterministic source-only ngrams, EOS boundary filter (EOS token = 0)."""
    b2=[];b3=[]
    for idx,source in enumerate(("train_fineweb.bin","train_tinystories.bin","train_instruct.bin")):
        mm=np.memmap(DATA_DIR/source,mode="r",dtype=np.uint16)
        rng=np.random.default_rng(seed+idx)
        ends=rng.integers(2,len(mm),size=per_family,dtype=np.int64)
        triples=np.stack((mm[ends-2],mm[ends-1],mm[ends]),axis=-1)
        triples=triples[(triples!=0).all(-1)]
        b2.extend(map(tuple,triples[:,1:].tolist()))
        b3.extend(map(tuple,triples.tolist()))
    return b2,b3

class ExactAdapter(nn.Module):
    def __init__(self,config,bigrams,trigrams):
        super().__init__()
        self.base=ExactKeyEngram(config)
        self.admission=self.base.admit(bigrams,trigrams)
        self.last_stats={}
    def forward(self,x,input_ids,left_ctx,qat=False):
        y,metrics=self.base(x,input_ids,left_ctx)
        self.last_stats={k:float(v.detach()) for k,v in metrics.items()}
        return y,metrics["gate_mean"]

def model_for(arm,config,grams):
    torch.manual_seed(1996)
    model=T64CSHybrid(T64CSConfig(**config,use_engram=arm!="none"))
    if arm=="exact":
        model.engram=ExactAdapter(model.cfg,*grams)
    return model

def run_arm(args,arm,tokenizer,docs,source_hashes,grams):
    p=args.root/arm
    p.mkdir(mode=0o700)
    shutil.copyfile(REFERENCE_PERSONA,p/"train_persona.bin")
    assert sha(p/"train_persona.bin")==sha(REFERENCE_PERSONA)
    config=dict(CFG,vocab_size=len(tokenizer),max_seq_len=512)
    model=model_for(arm,config,grams).to("cpu")
    device=torch.device(args.device)
    model=model.to(device)
    rng_seed=1996
    torch.manual_seed(rng_seed)
    mix={"fineweb":0.45,"tinystories":0.20,"instruct":0.33,"persona":0.02}
    sampler=MixtureSampler(DATA_DIR,p/"train_persona.bin",mix,args.seq,
                           tokenizer.eos_token_id,rng_seed,vocab_size=len(tokenizer))
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=0.1)
    qat_at=int(args.steps*.75)
    report=dict(schema="t64-isolated-collision-aware-full-lm-pilot-v1",arm=arm,
        seed=rng_seed,source_sha256=source_hashes,
        tokenizer_sha256=source_hashes["tokenizer/tokenizer.json"],
        frozen_persona_sha256=sha(REFERENCE_PERSONA),
        architecture=config,learning_tokens=0,steps=0,
        parameter_count=sum(x.numel() for x in model.parameters()),
        exact_key_tags_external_not_8MiB_RDRAM=True,
        heldout_no_full_fineweb_disjoint_proof=True,
        qat_final=True,
        no_model_release_authorized=True,
        source_family_validation_independent_of_declared_training_mixture=True,
        training_loss_history=[])
    if arm=="exact":
        a=model.engram.admission
        report["offline_training_source_admission"]={
            "bigram_distinct":a[0].distinct_keys,"bigram_installed":a[0].installed_keys,
            "bigram_refused_collisions":a[0].refused_alias_keys,
            "trigram_distinct":a[1].distinct_keys,"trigram_installed":a[1].installed_keys,
            "trigram_refused_collisions":a[1].refused_alias_keys}
    start=time.monotonic()
    for step in range(args.steps):
        model.enable_qat(step>=qat_at)
        rate=lr_at(step,args.steps,max(2,args.steps//10),args.lr,args.lr*.1)
        for pg in opt.param_groups: pg["lr"]=rate
        x,y,left=sampler.batch(args.batch,device)
        logits,_=model(x,left_ctx=left)
        loss=F.cross_entropy(logits.float().flatten(0,1),y.reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite train loss step {step+1} arm {arm}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if (step+1)%args.log_every==0 or step+1==args.steps:
            measured=dict(step=step+1,train_nll=round(float(loss),6),
                          elapsed_s=round(time.monotonic()-start,3))
            if arm=="exact":measured.update(model.engram.last_stats)
            report["training_loss_history"].append(measured)
            print("LM",arm,"step",step+1,"train_nll",measured["train_nll"],
                  "elapsed_s",measured["elapsed_s"],flush=True)
        if (step+1)%args.ckpt_every==0 or step+1==args.steps:
            ck={"step":step+1,"tokens_seen":(step+1)*args.batch*args.seq,
                "qat_enabled":model.qat_enabled,"arch_config":config,"arm":arm,
                "model_state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()}}
            torch.save(ck,p/f"ckpt_step_{step+1}.pt")
            # Do not move active model parameters: optimizer holds live references.
    model.eval()
    model=model.cpu()
    final_path=p/f"ckpt_step_{args.steps}.pt"
    report["final_checkpoint_sha256"]=sha(final_path)
    report["steps"]=args.steps
    report["learning_tokens"]=args.steps*args.batch*args.seq
    report["training_throughput_tok_s"]=round(report["learning_tokens"]/(time.monotonic()-start),2)
    nll=0.;nt=0
    for x,y,left in sampler.val_batches("fineweb",args.val_sequences,4,torch.device("cpu")):
        with torch.no_grad():logits,_=model(x,left_ctx=left)
        nll+=float(F.cross_entropy(logits.flatten(0,1).float(),y.flatten(),reduction="sum"));nt+=y.numel()
    report["exploratory_fineweb_nll"]=round(nll/nt,6)
    report["external_pandocs"]=evaluate_external(model,docs,gain=1.0)
    if arm=="exact":
        report["zero_start_gain_final"]=float(torch.tanh(model.engram.base.gain_raw.detach()))
    with (p/"receipt.json").open("x") as f:
        json.dump(report,f,sort_keys=True,indent=2);f.write("\n")
    print("COMPLETE",arm,report["exploratory_fineweb_nll"],
          report["external_pandocs"]["microaverage_nll"],flush=True)
    del model,opt,sampler

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--steps",type=int,default=120)
    ap.add_argument("--batch",type=int,default=4)
    ap.add_argument("--seq",type=int,default=96)
    ap.add_argument("--val-sequences",type=int,default=12)
    ap.add_argument("--log-every",type=int,default=20)
    ap.add_argument("--ckpt-every",type=int,default=120)
    ap.add_argument("--lr",type=float,default=0.0006)
    ap.add_argument("--device",default="mps")
    a=ap.parse_args()
    if a.root.exists() or not 10<=a.steps<=2000 or not 1<=a.batch<=16 or not 32<=a.seq<=256:
        raise SystemExit("unsafe/occupied root or geometry")
    q=json.loads(DEFAULT_QUEUE.read_text())
    source_hashes=check_source_pins(q)
    tokenizer=load_tokenizer(str(DATA_DIR/"tokenizer"))
    docs,_=pinned_docs(Path("/Volumes/NVM/Tensor64-Private/working/t64-corpus/cc0_pandocs_pilot_20261011"),
                       Path("training_material/source_manifests/pandocs_cc0_pilot.lock.json"),
                       tokenizer,a.seq)
    grams=admission_grams(1996,per_family=15000)
    a.root.mkdir(parents=True,mode=0o700)
    torch.set_num_threads(4)
    for arm in ARMS:
        if (a.root/arm).exists():raise SystemExit("arm path occupied")
        run_arm(a,arm,tokenizer,docs,source_hashes,grams)
    print("ALL_MATCHED_FULL_LM_PILOTS_COMPLETE",flush=True)
if __name__=="__main__":
    main()

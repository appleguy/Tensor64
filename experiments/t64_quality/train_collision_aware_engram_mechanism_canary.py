#!/usr/bin/env python3
"""Three-seed controlled *mechanistic* Engram collision learning canary.

Exact same two synthetic n-gram inputs are intentionally mapped to identical
bigram AND trigram slots. Compare current aliased HashedEngram, no memory, and
the isolated ExactKeyEngram prototype using identical labeled trials.

This does not train, rank, alter, or export any actual Tensor64 language model;
it tests only the causal possibility that key verification distinguishes
colliding n-grams when the old tables cannot.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import nn
from experiments.t64_quality.collision_aware_engram import ExactKeyEngram,hash_ids
from experiments.t64_quality.t64cs_hybrid import HashedEngram,T64CSConfig

SEEDS=(1996,2026,4096)
STEPS=250
BATCH=64
EVAL_SAMPLES=256

def find_double_collision(slots:int=17, vocab:int=256)->tuple[tuple[int,int,int],tuple[int,int,int]]:
    prefix=(2,1)
    seen={}
    for final in range(1,vocab):
        tri=torch.tensor([[*prefix,final]],dtype=torch.long)
        big=tri[:,1:]
        pair=(int(hash_ids(big,slots).item()),int(hash_ids(tri,slots).item()))
        if pair in seen:
            return (*prefix,seen[pair]),(*prefix,final)
        seen[pair]=final
    raise RuntimeError("no double collision in finite candidate set")

class ClassifyEngram(nn.Module):
    def __init__(self,cfg,kind,pairs):
        super().__init__()
        self.kind=kind
        if kind=="exact":
            self.memory=ExactKeyEngram(cfg,slots=cfg.engram_slots)
            freq=pairs[0]
            rare=pairs[1]
            self.admission=self.memory.admit([freq[1:]]*80+[rare[1:]]*20,
                                             [freq]*80+[rare]*20)
        elif kind=="hashed":
            self.memory=HashedEngram(cfg)
        elif kind=="none":
            self.memory=None
        else:raise ValueError(kind)
        self.output=nn.Linear(cfg.d_model,2)
        # Frozen positional/embedding backbone is exactly the same zero vector
        # for both keys; only retrieval distinguishes classes.
        self.d_model=cfg.d_model
    def forward(self,tokens,contexts):
        x=torch.zeros((len(tokens),1,self.d_model),dtype=torch.float32)
        if self.kind=="exact":
            y,_=self.memory(x,tokens[:,None],contexts)
        elif self.kind=="hashed":
            y,_=self.memory(x,tokens[:,None],contexts)
        else:
            y=x
        return self.output(y[:,0,:])

def train_arm(cfg,pairs,kind:str,seed:int)->dict:
    torch.manual_seed(seed)
    model=ClassifyEngram(cfg,kind,pairs)
    opt=torch.optim.AdamW(model.parameters(),lr=.03,weight_decay=0.0)
    labels=torch.arange(BATCH)%2
    # Same train minibatches for all arms, but seeded shuffling.
    g=torch.Generator().manual_seed(seed+11111)
    for step in range(STEPS):
        labels=torch.randint(0,2,(BATCH,),generator=g)
        tok=torch.tensor([pairs[int(j)][-1] for j in labels],dtype=torch.long)
        ctx=torch.tensor([pairs[int(j)][:2] for j in labels],dtype=torch.long)
        logits=model(tok,ctx)
        loss=F.cross_entropy(logits,labels)
        if not torch.isfinite(loss):raise RuntimeError("nonfinite training loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        labels=torch.tensor([i%2 for i in range(EVAL_SAMPLES)],dtype=torch.long)
        tok=torch.tensor([pairs[int(j)][-1] for j in labels],dtype=torch.long)
        ctx=torch.tensor([pairs[int(j)][:2] for j in labels],dtype=torch.long)
        logits=model(tok,ctx)
        nll=float(F.cross_entropy(logits,labels))
        acc=float((logits.argmax(-1)==labels).float().mean())
    result=dict(arm=kind,seed=seed,training_steps=STEPS,
                tokens_seen=STEPS*BATCH,heldout_draws=EVAL_SAMPLES,
                heldout_accuracy=round(acc,5),heldout_nll=round(nll,6),
                learned_gain=float(model.memory.gain_raw.detach())
                if kind=="exact" else None)
    if kind=="exact":
        result["admitted_bigram_keys"]=model.admission[0].installed_keys
        result["refused_alias_bigram_keys"]=model.admission[0].refused_alias_keys
        result["admitted_trigram_keys"]=model.admission[1].installed_keys
        result["refused_alias_trigram_keys"]=model.admission[1].refused_alias_keys
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists() or a.output.is_symlink():raise SystemExit("create-only output exists")
    torch.set_num_threads(2)
    cfg=T64CSConfig(vocab_size=256,d_model=32,n_heads=1,n_kv_heads=1,
                    head_dim=32,engram_dim=8,engram_slots=17)
    pairs=find_double_collision(cfg.engram_slots,cfg.vocab_size)
    assert pairs[0]!=pairs[1]
    both2=[int(hash_ids(torch.tensor([k[1:]]),cfg.engram_slots)[0]) for k in pairs]
    both3=[int(hash_ids(torch.tensor([k]),cfg.engram_slots)[0]) for k in pairs]
    assert both2[0]==both2[1] and both3[0]==both3[1]
    report={
       "schema":"t64-engram-key-collision-mechanistic-controlled-canary-v1",
       "private":True,"production_training_mutated":False,"language_model_quality_evaluated":False,
       "synthetic_training_only":True,
       "reason":"two distinct ngrams map to the same hashed bigram AND trigram slots",
       "source_token_ids_not_exported":True,
       "same_frozen_zero_input_features_for_each_class":True,
       "dataset_independent_of_training_sources":True,
       "evaluation_key_family_overlap_with_synthetic_training":True,
       "seeds":SEEDS,"steps_per_arm":STEPS,"train_batch":BATCH,
       "heldout_synthetic_balanced_draws":EVAL_SAMPLES,
       "hash_slots":cfg.engram_slots,
       "reports":[]
    }
    for seed in SEEDS:
        for arm in ("none","hashed","exact"):
            r=train_arm(cfg,pairs,arm,seed)
            report["reports"].append(r)
            print(seed,arm,"nll",r["heldout_nll"],"accuracy",r["heldout_accuracy"],flush=True)
    with a.output.open("x") as fd:
        json.dump(report,fd,indent=2,sort_keys=True);fd.write("\n")
if __name__=="__main__":main()

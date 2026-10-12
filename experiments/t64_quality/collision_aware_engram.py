#!/usr/bin/env python3
"""Prototype fingerprint-guarded Engram for N64/SC64 training co-design.

Unlike T64CS HashedEngram, this table refuses to return an unrelated n-gram's
vector when distinct keys hash to one slot. A deterministic frequency-based
offline admission step chooses a key per slot; all other keys miss and produce
zero. Trainable residual gain begins at EXACT zero. This prototype is entirely
separate from active trainers and cannot load/overwrite a production checkpoint.

Proposed SD layout: for each bigram/trigram slot, a fingerprint/key and INT4
embedding must be co-located so a false hit is rejected before adding a
residual. Actual sector packing/latency still requires native validation.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import math
from typing import Iterable,Sequence
import torch
from torch import nn
import torch.nn.functional as F
from experiments.t64_quality.t64cs_hybrid import T64CSConfig,ngram_slot_ids,RMSNorm

EMPTY_KEY=-1
BASE=1<<14 # 14-bit token incl sentinel: vocab_size 8192
@dataclass(frozen=True)
class AdmissionStats:
    distinct_keys:int
    installed_keys:int
    refused_alias_keys:int
    duplicate_samples:int

def pack_key(tokens:torch.Tensor)->torch.Tensor:
    if tokens.ndim<1 or tokens.shape[-1] not in (2,3):
        raise ValueError("only bigram and trigram keys supported")
    if tokens.numel() and (int(tokens.min())<0 or int(tokens.max())>=BASE):
        raise ValueError("token IDs exceed 14-bit sentinel-safe range")
    result=tokens[...,0].long()
    for i in range(1,tokens.shape[-1]):
        result=result*BASE+tokens[...,i].long()
    return result

def ngram_keys(input_ids:torch.Tensor,sentinel:int,left_ctx:torch.Tensor|None=None):
    b,_=input_ids.shape
    if left_ctx is None:
        left_ctx=torch.full((b,2),sentinel,dtype=input_ids.dtype,device=input_ids.device)
    full=torch.cat((left_ctx.long(),input_ids.long()),dim=1)
    bi=pack_key(torch.stack((full[:,1:-1],full[:,2:]),dim=-1))
    tri=pack_key(torch.stack((full[:,:-2],full[:,1:-1],full[:,2:]),dim=-1))
    return bi,tri

def plan_one_table(grams:Iterable[Sequence[int]],slots:int,hasher)->tuple[torch.Tensor,AdmissionStats]:
    if slots<2:raise ValueError("at least 2 hash slots required")
    counts=Counter(tuple(int(t) for t in gram) for gram in grams)
    if not counts:raise ValueError("empty n-gram input")
    keys=torch.tensor(list(counts),dtype=torch.long)
    if keys.ndim!=2 or keys.shape[1] not in (2,3):raise ValueError("wrong gram arity")
    ids=hasher(keys,slots)
    occupants={}
    for gram,idx in zip(counts,ids.tolist()):
        count=counts[gram]
        # Highest frequency wins. On ties, stable lexicographic priority.
        priority=(-count,gram)
        if idx not in occupants or priority<occupants[idx][0]:
            occupants[idx]=(priority,gram)
    out=torch.full((slots,),EMPTY_KEY,dtype=torch.long)
    for idx,(_,gram) in occupants.items():
        out[idx]=pack_key(torch.tensor(gram,dtype=torch.long))
    samples=sum(counts.values())
    return out,AdmissionStats(
        distinct_keys=len(counts),installed_keys=len(occupants),
        refused_alias_keys=len(counts)-len(occupants),
        duplicate_samples=samples-len(counts)
    )

def hash_ids(keys:torch.Tensor,slots:int)->torch.Tensor:
    """Hashes exact source ordered 2/3 token IDs with model's uint32 law."""
    if keys.ndim!=2 or keys.shape[1] not in (2,3):raise ValueError("bad key geometry")
    # Exact reference positions: two left-context tokens plus final token.
    filler=torch.zeros((len(keys),2),dtype=torch.long)
    if keys.shape[1]==2:
        filler[:,1]=keys[:,0]
    else:
        filler=keys[:,:2]
    b,t=ngram_slot_ids(keys[:,-1:],slots,BASE-1,left_ctx=filler)
    return (b if keys.shape[1]==2 else t).flatten().cpu()

class ExactKeyEngram(nn.Module):
    """Dense train-time embedding table with read-only key admission and no-hit zero.

    Deployment would stream the small, exact-match-fingerprint + quantized value
    from SC64/microSD; full dense embeddings are host-side training constructs.
    """
    def __init__(self,cfg:T64CSConfig,*,slots:int|None=None):
        super().__init__()
        if cfg.vocab_size>=BASE:raise ValueError("vocabulary/sentinel exceeds 14 bits")
        self.dim=cfg.engram_dim
        self.sentinel=cfg.vocab_size
        self.slots=slots or cfg.engram_slots
        self.register_buffer("key2",torch.full((self.slots,),EMPTY_KEY,dtype=torch.long))
        self.register_buffer("key3",torch.full((self.slots,),EMPTY_KEY,dtype=torch.long))
        self.bigram=nn.Embedding(self.slots,self.dim)
        self.trigram=nn.Embedding(self.slots,self.dim)
        self.mem_norm=RMSNorm(2*self.dim,eps=cfg.rms_norm_eps)
        self.key_proj=nn.Linear(2*self.dim,cfg.d_model,bias=False)
        self.value_proj=nn.Linear(2*self.dim,cfg.d_model,bias=False)
        self.h_norm=RMSNorm(cfg.d_model,eps=cfg.rms_norm_eps)
        self.k_norm=RMSNorm(cfg.d_model,eps=cfg.rms_norm_eps)
        self.register_buffer("zero",torch.tensor(0.0))
        # Exactly zero injection for safe cold start; gradient can open gain.
        self.gain_raw=nn.Parameter(torch.zeros(()))
        self.scale=1/math.sqrt(cfg.d_model)
    @torch.no_grad()
    def admit(self,bigrams:Iterable[Sequence[int]],trigrams:Iterable[Sequence[int]]):
        if bool(self.gain_raw.detach().abs().item()>0):
            raise RuntimeError("cannot alter slot admission after training began")
        p2,s2=plan_one_table(bigrams,self.slots,hash_ids)
        p3,s3=plan_one_table(trigrams,self.slots,hash_ids)
        self.key2.copy_(p2.to(self.key2.device))
        self.key3.copy_(p3.to(self.key3.device))
        return s2,s3
    def forward(self,x:torch.Tensor,ids:torch.Tensor,left_ctx:torch.Tensor|None=None):
        if x.shape[:2]!=ids.shape:raise ValueError("embedding/token alignment mismatch")
        s2,s3=ngram_slot_ids(ids,self.slots,self.sentinel,left_ctx=left_ctx)
        if ids.device.type == "mps":
            # MPS rounds some int64 packed n-gram fingerprints, potentially
            # creating false hits. Verify true keys on CPU before retrieving
            # differentiable embeddings on MPS. The tags never need gradient.
            with torch.no_grad():
                cpu_ids=ids.detach().cpu()
                cpu_left=None if left_ctx is None else left_ctx.detach().cpu()
                k2,k3=ngram_keys(cpu_ids,self.sentinel,left_ctx=cpu_left)
                s2cpu,s3cpu=ngram_slot_ids(cpu_ids,self.slots,self.sentinel,left_ctx=cpu_left)
                hit2=(self.key2.detach().cpu()[s2cpu]==k2).to(ids.device)
                hit3=(self.key3.detach().cpu()[s3cpu]==k3).to(ids.device)
        else:
            k2,k3=ngram_keys(ids,self.sentinel,left_ctx=left_ctx)
            hit2=(self.key2[s2]==k2)
            hit3=(self.key3[s3]==k3)
        v2=self.bigram(s2)*hit2.unsqueeze(-1)
        v3=self.trigram(s3)*hit3.unsqueeze(-1)
        both=torch.cat((v2,v3),dim=-1)
        # No hit -> exactly zero, RMSNorm+projection have no bias.
        mem=self.mem_norm(both)
        query=self.h_norm(x)
        k=self.k_norm(self.key_proj(mem))
        gate=torch.sigmoid((query*k).sum(-1,keepdim=True)*self.scale)
        hit=(hit2|hit3).unsqueeze(-1)
        contribution=self.value_proj(mem)*gate*hit
        gain=torch.tanh(self.gain_raw)
        return x+gain*contribution,{"gain":gain.detach(),"bigram_hit":hit2.float().mean().detach(),
                                   "trigram_hit":hit3.float().mean().detach(),
                                   "gate_mean":gate.mean().detach()}

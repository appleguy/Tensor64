"""Numerical MoE routing diagnostics for future CUDA training.

No changes to pinned T64CSHybrid behavior, optimizer, data or checkpoints.
Shows why nominal Top2 per-layer expert fetch counts assume effective
capacity/balance; it DOES NOT evaluate trained routers or N64 hardware.
"""
from __future__ import annotations
import math
from typing import Any
import numpy as np

def allocation_stats(expert_ids:np.ndarray,num_experts:int,capacity_factor:float)->dict[str,Any]:
    if expert_ids.ndim != 2 or not 1<=expert_ids.shape[1]<=num_experts:
        raise ValueError("expected n_tokens x topk expert IDs")
    if (num_experts<2 or capacity_factor<=0 or
        np.any(expert_ids<0) or np.any(expert_ids>=num_experts)):
        raise ValueError("invalid expert ids or capacity factor")
    n,k=expert_ids.shape
    if n<=0:raise ValueError("no routed tokens")
    capacity=max(1,math.ceil(capacity_factor*n*k/num_experts))
    counts=np.bincount(expert_ids.reshape(-1),minlength=num_experts)
    accepted=np.minimum(counts,capacity)
    drop_count=int(np.maximum(counts-capacity,0).sum())
    probs=counts/(n*k)
    entropy=float(-np.sum(probs[probs>0]*np.log(probs[probs>0]))/np.log(num_experts))
    mean=n*k/num_experts
    return dict(tokens=n,experts=num_experts,topk=k,capacity_factor=capacity_factor,
        capacity_per_expert=capacity,total_assignments=n*k,raw_counts=counts.astype(int).tolist(),
        accepted_count=int(accepted.sum()),drop_count=drop_count,
        dropped_fraction=round(drop_count/(n*k),7),
        expert_load_cv=round(float(np.std(counts)/mean),6),
        worst_expert_load_to_mean=round(float(np.max(counts)/mean),6),
        distinct_experts_hit=int(np.count_nonzero(counts)),
        normalized_expert_selection_entropy=round(entropy,6))

def select_topk(logits:np.ndarray,topk:int)->np.ndarray:
    if logits.ndim!=2 or not np.all(np.isfinite(logits)):
        raise ValueError("logits must be finite 2D")
    if not 1<=topk<=logits.shape[1]:raise ValueError("bad topk")
    return np.argsort(-logits,axis=1,kind="stable")[:,:topk].astype(np.int64)

def temporal_reuse(prev:np.ndarray,nxt:np.ndarray)->float:
    if prev.shape!=nxt.shape:raise ValueError("different token/topk tensors")
    # Fraction of next-token assignments already present in the previous
    # token's topk. This bounds potential cache reuse, not measured PI hits.
    return float((prev[:,None,:] == nxt[:,:,None]).any(axis=-1).mean())

def simulate(n_tokens:int=8192,experts:int=32,topk:int=2,
             capacity_factor:float=1.5,seed:int=1996,scenario:str="balanced"):
    rng=np.random.default_rng(seed)
    logits=rng.standard_normal((n_tokens,experts))
    if scenario=="balanced":pass
    elif scenario=="moderate_skew":
        logits[:,0]+=1.0
        logits[:,1:4]+=.3
    elif scenario=="severe_skew":
        logits[:,0]+=3.0
        logits[:,1:4]+=.75
    else:raise ValueError("unknown scenario")
    choices=select_topk(logits,topk)
    info=allocation_stats(choices,experts,capacity_factor)
    # Frozen underlying router logits slightly perturbed between adjacent
    # decoded tokens; model-dependent, deliberately synthetic stress.
    nxt=select_topk(logits+.2*rng.standard_normal(logits.shape),topk)
    info["synthetic_next_token_topk_reuse"]=round(temporal_reuse(choices,nxt),6)
    info["scenario"]=scenario
    info["router_trained"]=False
    info["expert_cache_PI_hits_measured"]=False
    return info

def probe_suite(seed:int=1996)->dict[str,Any]:
    runs=[simulate(experts=e,topk=k,capacity_factor=cf,seed=seed,scenario=s)
          for (e,k) in ((16,2),(32,2),(8,1),(32,1))
          for cf in (1.0,1.5,2.0)
          for s in ("balanced","moderate_skew","severe_skew")]
    return dict(schema="t64-synthetic-moe-routing-capacity-probe-v1",
                note="Random synthetic router logits, never learned MoE checkpoint or N64 DMA timing",
                seed=seed,source_data_training_performed=False,scenarios=runs)

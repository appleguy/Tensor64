#!/usr/bin/env python3
"""Read-only causal retrieval-strength evaluation on pinned mature private checkpoints.

Intervene only at Engram(x): x + alpha*(Engram(x)-x), alpha in [0,1].
Frozen model, no gradients/optimizer, QAT as saved, consistent token sequences.
Losses are exploratory because original FineWeb validation is not source-certified.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.t64_quality.probe_ultra_engram_causal_ablation import prepare_batch
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.ultra_architecture_sweep import DEFAULT_QUEUE,sha

DEFAULT_ROOT=Path("/Volumes/NVM/Tensor64-Private/working/t64q1/sweeps/architecture_followon_v1_20261012")
ARMS=("F1_hybrid_top1_cap15_control","F2_hybrid_top1_cap3")
GAINS=(0.0,0.25,0.5,0.75,1.0)
SEEDS=(1996,2026,4096)

class GainScaledEngram(nn.Module):
    def __init__(self,original:nn.Module,gain:float):
        super().__init__()
        if not 0<=gain<=1:raise ValueError("gain must be in [0,1]")
        self.original=original
        self.gain=float(gain)
    def forward(self,x,input_ids,left_ctx,qat=False):
        y,gate=self.original(x,input_ids,left_ctx,qat=qat)
        return x+self.gain*(y-x), gate

def per_seq_loss(logits,targets):
    b,s,v=logits.shape
    return F.cross_entropy(logits.float().reshape(b*s,v),targets.reshape(b*s),reduction="none").reshape(b,s).mean(1).tolist()

def compare_one(root:Path,arm:str,queue:Path,seeds:tuple[int,...],batch:int,seq:int):
    path=root/("study_"+arm)
    rec=json.loads((path/"training_launch_receipt.json").read_text())
    pt=path/"final.pt"
    if rec.get("status")!="FINISHED_EXIT_0" or sha(pt)!=rec.get("final.pt_sha256"):
        raise RuntimeError("unverified checkpoint: "+arm)
    chk=torch.load(pt,map_location="cpu",weights_only=True)
    cfg=T64CSConfig(**chk["arch_config"])
    if not cfg.use_engram or chk["step"]!=12000:raise RuntimeError("incorrect Engram checkpoint")
    model=T64CSHybrid(cfg)
    model.load_state_dict(chk["model_state_dict"],strict=True)
    model.eval()
    model.enable_qat(bool(chk["qat_enabled"]))
    orig=model.engram
    if orig is None:raise RuntimeError("no Engram module")
    by_gain={str(g):[] for g in GAINS}
    gate_means=[]
    try:
        with torch.no_grad():
            for seed in seeds:
                x,y,left=prepare_batch(queue,batch=batch,seq=seq,seed=seed)
                for gain in GAINS:
                    model.engram=GainScaledEngram(orig,gain)
                    logits,_=model(x,left_ctx=left)
                    loss=per_seq_loss(logits,y)
                    if not all(math.isfinite(v) for v in loss):
                        raise RuntimeError("nonfinite validation loss")
                    by_gain[str(gain)].extend(loss)
                    if gain==1.0:gate_means.append(model.last_stats.get("engram_gate_mean"))
                print("FINISHED_BATCH",arm,seed,"0/1 losses",
                      round(np.mean(by_gain["0.0"][-batch:]),5),
                      round(np.mean(by_gain["1.0"][-batch:]),5),flush=True)
    finally:
        model.engram=orig
    stats={}
    baseline=np.asarray(by_gain["0.0"],dtype=np.float64)
    for gain in GAINS:
        val=np.asarray(by_gain[str(gain)],dtype=np.float64)
        diff=val-baseline
        stats[str(gain)]={
            "mean_nll":round(float(val.mean()),6),
            "delta_nll_vs_zero_gain_positive_is_worse":round(float(diff.mean()),6),
            "paired_sequence_delta_stddev":round(float(diff.std(ddof=1)),6),
            "sampled_sequences":len(val)
        }
    best=min(GAINS,key=lambda g:stats[str(g)]["mean_nll"])
    return {
        "arm":arm,"trained_steps":chk["step"],"training_tokens_seen":chk["tokens_seen"],
        "checkpoint_final_sha256":rec["final.pt_sha256"],
        "trained_entire_run_with_unscaled_engram":True,
        "qat_as_saved":bool(chk["qat_enabled"]),
        "gain_profile":stats,"minimum_sampled_nll_gain":best,
        "engram_gate_means_at_gain1":gate_means,
        "interpretation":"within-model causal sensitivity; setting gain changes evaluated model, does not retrain; legacy source not independent"
    }

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=DEFAULT_ROOT)
    parser.add_argument("--queue",type=Path,default=DEFAULT_QUEUE)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--batch",type=int,default=4)
    parser.add_argument("--seq",type=int,default=128)
    parser.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    parser.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    a=parser.parse_args()
    if a.output.exists() or a.output.is_symlink():raise SystemExit("create-only output path occupied")
    torch.set_num_threads(4)
    report={
        "schema":"t64-private-engram-gain-ablation-v1",
        "source_queue_sha256":sha(a.queue),
        "private":True,"release_authorized":False,"quality_winner_certified":False,
        "training_data_or_checkpoints_mutated":False,
        "validation_note":"frozen legacy FineWeb, not certified source-disjoint; no gold conclusion",
        "batch":a.batch,"seq":a.seq,"seeds":a.seeds,
        "gain_values":GAINS,
        "results":[compare_one(a.root,name,a.queue,tuple(a.seeds),a.batch,a.seq) for name in a.arms]
    }
    with a.output.open("x") as f:
        json.dump(report,f,sort_keys=True,indent=2);f.write("\n")
    for r in report["results"]:
        print("SUMMARY",r["arm"],r["minimum_sampled_nll_gain"],
              [(g,v["mean_nll"]) for g,v in r["gain_profile"].items()],flush=True)
if __name__=="__main__":main()

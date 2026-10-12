#!/usr/bin/env python3
"""Read-only matched elastic-depth inference on two private mature checkpoints.

Compare trained F5/F6 at inference active_loops=3,4,5,6 on identical
legacy FineWeb tokens. Never retrain or mutate checkpoint. Existing validation
is exploratory, not source-certified independent.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import torch
import torch.nn.functional as F

from experiments.t64_quality.t64cs_hybrid import T64CSHybrid,T64CSConfig,footprint_report
from experiments.t64_quality.probe_ultra_engram_causal_ablation import prepare_batch
from experiments.t64_quality.ultra_architecture_sweep import DEFAULT_QUEUE,sha

ROOT=Path("/Volumes/NVM/Tensor64-Private/working/t64q1/sweeps/architecture_followon_v1_20261012")
ARMS=("F5_elastic6_train3to6","F6_elastic6_inject_train3to6")
DEPTHS=(3,4,5,6)


def one_arm(name:str,root:Path,x:torch.Tensor,y:torch.Tensor,left:torch.Tensor)->dict:
    p=root/("study_"+name)
    receipt=json.loads((p/"training_launch_receipt.json").read_text())
    ckpath=p/"final.pt"
    if receipt.get("status")!="FINISHED_EXIT_0" or sha(ckpath)!=receipt.get("final.pt_sha256"):
        raise RuntimeError("mature checkpoint missing or not verified: "+name)
    ck=torch.load(ckpath, map_location="cpu",weights_only=True)
    cfg=T64CSConfig(**ck["arch_config"])
    if cfg.loops!=6 or cfg.train_loops_min!=3 or cfg.use_moe or cfg.use_engram:
        raise RuntimeError("not a matching elastic-depth study")
    model=T64CSHybrid(cfg)
    model.load_state_dict(ck["model_state_dict"],strict=True)
    model.eval()
    model.enable_qat(bool(ck["qat_enabled"]))
    gates=(model.loop_gate.detach().float().tolist() if model.loop_gate is not None else None)
    res=[]
    with torch.no_grad():
        for depth in DEPTHS:
            model.active_loops=depth
            start=time.perf_counter()
            logits,_=model(x,left_ctx=left)
            loss=float(F.cross_entropy(logits.float().reshape(-1,logits.size(-1)),y.reshape(-1)))
            if not torch.isfinite(torch.tensor(loss)):
                raise RuntimeError("nonfinite depth loss")
            projected_cfg=T64CSConfig(**{**ck["arch_config"],"loops":depth,"train_loops_min":0})
            fp=footprint_report(projected_cfg)
            res.append({
                "active_inference_loops":depth,
                "sample_nll_exploratory":round(loss,6),
                "modelled_n64_current_kernel_tok_s_at_depth":round(fp["compute"]["est_tok_s_current_kernels"],5),
                "cpu_forward_seconds_not_n64_time":round(time.perf_counter()-start,4),
                "actual_n64_benchmark":False,
            })
            print(name,depth,loss,flush=True)
    return {"arm":name,"checkpoint_step":ck["step"],"tokens_seen":ck["tokens_seen"],
            "qat_enabled":bool(ck["qat_enabled"]),"loop_injection_gates":gates,"depths":res}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--queue",type=Path,default=DEFAULT_QUEUE)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--batch",type=int,default=2)
    parser.add_argument("--seq",type=int,default=96)
    args=parser.parse_args()
    if args.output.exists() or args.output.is_symlink():raise SystemExit("create-only output exists")
    torch.set_num_threads(4)
    x,y,left=prepare_batch(args.queue,batch=args.batch,seq=args.seq)
    report={
        "schema":"t64-elastic-depth-frozen-QAT-ablation-v1",
        "private_only":True,"model_release_authorized":False,
        "validation_quality_certified":False,
        "dataset_note":"Legacy FineWeb validation; independent source-family heldout not certified",
        "same_input_batch":True,"batch":args.batch,"seq":args.seq,
        "source_queue_sha256":sha(args.queue),
        "models":[one_arm(arm,args.root,x,y,left) for arm in ARMS]
    }
    with args.output.open("x") as file:
        json.dump(report,file,indent=2,sort_keys=True);file.write("\n")
if __name__=="__main__":main()

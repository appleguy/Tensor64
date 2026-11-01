#!/usr/bin/env python3
"""Two-arm T64CSHybrid real forward/backward smoke on SYNTHETIC byte targets.

Not a curriculum, teacher inference or scientific student-quality comparison.
No student checkpoint is persisted. Host CPU only; never touches GPU leases.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from experiments.t64_quality.t64cs_hybrid import T64CSConfig,T64CSHybrid
from experiments.teacher_transfer_v1.posttrained_byte_kd_torch_v1 import (
    combined_assistant_ce_byte_kd,load_pinned_student_map)

def digest(p:Path)->str:return hashlib.sha256(p.read_bytes()).hexdigest()

def run(map_path:Path,out:Path):
    if out.exists() or out.is_symlink():
        raise FileExistsError("create-only synthetic train receipt")
    torch.set_num_threads(2)
    torch.manual_seed(20261101)
    device=torch.device("cpu")
    mapping=load_pinned_student_map(map_path,device)
    cfg=T64CSConfig(
        vocab_size=16384,d_model=32,n_heads=2,n_kv_heads=1,head_dim=16,
        max_seq_len=128,n_physical_layers=1,loops=2,shared_ffn_hidden=64,
        num_experts=2,expert_ffn_hidden=32,top_k=1,use_moe=False,
        use_engram=False,head_rank=16,head_tied_input=False)
    base=T64CSHybrid(cfg).cpu()
    teacher_mixture=torch.zeros(1,32,258,dtype=torch.float32)
    x=torch.randint(2,512,(1,32),device=device)
    y=torch.roll(x,-1,1).clone()
    # Synthetic assistant-only supervision, not a C1 record.
    y[0,:8]=-100
    y[0,30]=0
    y[0,31]=-100
    kd_mask=torch.zeros((1,32),dtype=torch.bool)
    kd_mask[:,8:23]=True
    for j in range(32):
        if y[0,j]>=2:
            byte=int(mapping[int(y[0,j])])
            if byte<256:
                teacher_mixture[0,j,byte]=0.85
                teacher_mixture[0,j,(byte+1)%256]+=0.148
                teacher_mixture[0,j,256]=0.001
                teacher_mixture[0,j,257]=0.001
            else:
                kd_mask[0,j]=False
                teacher_mixture[0,j,ord("a")]=0.998
                teacher_mixture[0,j,256]=0.001
                teacher_mixture[0,j,257]=0.001
        else:
            teacher_mixture[0,j,ord("a")]=0.998
            teacher_mixture[0,j,256]=0.001
            teacher_mixture[0,j,257]=0.001
    if not kd_mask.any() or torch.any(kd_mask & (y<=1)):
        raise ValueError("invalid synthetic KD dose")
    initial=copy.deepcopy(base.state_dict())
    steps=[]
    started=time.monotonic()
    for arm,w in (("matched_ce_only",0.),("ce_plus_synthetic_bytekd",0.25)):
        model=T64CSHybrid(cfg).cpu()
        model.load_state_dict(initial)
        optimizer=torch.optim.AdamW(model.parameters(),lr=1.e-3)
        before=next(model.parameters()).detach().clone()
        optimizer.zero_grad(set_to_none=True)
        logits,_=model(x)
        if logits.shape!=(1,32,16384):
            raise RuntimeError("unexpected student logits shape")
        loss,metrics=combined_assistant_ce_byte_kd(
             logits,y,teacher_mixture,kd_mask,mapping,kd_weight=w)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite student native loss")
        loss.backward()
        grads=[p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not any(torch.any(g.abs()>0).item() for g in grads):
            raise RuntimeError("no student parameters receive gradient")
        if any(not torch.isfinite(g).all().item() for g in grads):
            raise RuntimeError("nonfinite gradient")
        optimizer.step()
        changed=not torch.equal(before,next(model.parameters()).detach())
        if not changed:
            raise RuntimeError("model weights did not change")
        steps.append({"arm":arm,"loss_nats":float(loss.detach()),
                      "actual_supervised_assistant_positions":int((y!=-100).sum()),
                      "synthetic_KD_eligible_positions":int(kd_mask.sum()),
                      "nonzero_KD_dose":metrics["nonzero_kd_dose"],
                      "mathematically_verified_loss_receipt":metrics,
                      "finite_gradients":True,"parameter_update":True})
    output={
        "schema":"tensor64-instruction-byte-kd-real-student-synthetic-control-v1",
        "scope":"HOST_CPU_STUDENT_SCRATCH_SYNTHETIC_LABELS",
        "teacher_logits_present":False,"teacher_model_loaded":False,
        "uses_C1_source_text":False,"curriculum_training_consumed":False,
        "quality_measured":False,"checkpoint_saved":False,
        "gpu_used":False,"paid_cloud_consumption_usd":0,
        "model_class":"T64CSHybrid","actual_student_vocab_size":16384,
        "student_map_sha256":digest(map_path),
        "student_model_module_sha256":digest(Path(sys.modules[T64CSHybrid.__module__].__file__)),
        "loss_module_sha256":digest(Path(sys.modules[combined_assistant_ce_byte_kd.__module__].__file__)),
        "device":"cpu","steps":steps,"wall_seconds":round(time.monotonic()-started,3)}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(output,indent=2,sort_keys=True)+"\n",encoding="utf8")
    if json.loads(out.read_text())!=output:
        raise IOError("receipt readback failed")
    print(json.dumps({"out":str(out),"sha256":digest(out),
             "ce_only_valid":steps[0]["nonzero_KD_dose"]==0,
             "byte_kd_dose":steps[1]["nonzero_KD_dose"],
             "changed_both_arms":all(s["parameter_update"] for s in steps),
             "wall_seconds":output["wall_seconds"]}))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--map",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.map,args.out)

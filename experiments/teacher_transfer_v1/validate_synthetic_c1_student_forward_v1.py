#!/usr/bin/env python3
"""Forward-only end-to-end C1 -> native-score target -> actual Ultra16K head proof.

Teacher targets MUST be explicitly synthetic fixture. No source text training,
no optimizer/backward/checkpoint, no GPU and no quantitative student quality.
Proves exact global position and C1 loss-mask wiring for 21 source records.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import struct
import time

import numpy as np
import torch

from experiments.t64_quality.t64cs_hybrid import T64CSConfig,T64CSHybrid
from experiments.teacher_transfer_v1.posttrained_byte_kd_torch_v1 import (
    load_pinned_student_map,combined_assistant_ce_byte_kd)
from experiments.teacher_transfer_v1.posttrained_c1_scoring_requests_v1 import checked_input

def sha(p:Path):return hashlib.sha256(p.read_bytes()).hexdigest()

def load_shard(source:Path,expected_teacher:str):
    receipt=json.loads((source/"MANIFEST.json").read_text())
    if receipt["source_teacher_model"]!=expected_teacher or (
        not receipt["not_student_training_ready"] or
        receipt["source_full_logp_rows"]<600 or
        receipt["evidence"]!="SOURCE_LOGP_PROJECTED_NEEDS_INDEPENDENT_NATIVE_SCORER_PROOF" or
        not source.name.startswith("SYNTHETIC_C1_TARGETS_")):
        raise ValueError("only unqualified synthetic C1 shard may be used for forward-only smoke")
    arrays={}
    for name,dt in (("byte_targets.f32le","<f4"),
                    ("student_global_positions.u32le","<u4"),
                    ("strict_byte_target_mask.u8","u1")):
        filename=source/name
        if sha(filename)!=receipt["output_files"][name]["sha256"]:
            raise ValueError("synthetic source shard checksum changed")
        arrays[name]=np.fromfile(filename,dtype=dt)
    rows=receipt["source_full_logp_rows"]
    q=arrays["byte_targets.f32le"].reshape(rows,258)
    positions=arrays["student_global_positions.u32le"]
    mask=arrays["strict_byte_target_mask.u8"].astype(bool)
    if len(set(positions.tolist()))!=rows or len(mask)!=rows or (
        np.max(np.abs(q.sum(axis=1,dtype=np.float64)-1))>2e-5):
        raise ValueError("synthetic projected target format/categorical mass wrong")
    return receipt,positions,mask,q

def run(c1:Path,model_root:Path,shard:Path,teacher:str,out:Path):
    if out.exists() or out.is_symlink():
        raise FileExistsError("create-only forward-only receipt")
    torch.set_num_threads(2)
    torch.manual_seed(20261101)
    c1receipt,rows,spans,ids,flags=checked_input(c1)
    receipt,positions,valid,q=load_shard(shard,teacher)
    mapping=load_pinned_student_map(
        model_root/"firstbyte-001/ultra16k-byte-events.u16")
    ref=dict(zip(positions.tolist(),[(bool(ok),probs) for ok,probs in zip(valid,q)]))
    cfg=T64CSConfig(
        vocab_size=16384,d_model=32,n_heads=2,n_kv_heads=1,head_dim=16,
        max_seq_len=256,n_physical_layers=1,loops=2,shared_ffn_hidden=64,
        num_experts=2,expert_ffn_hidden=32,top_k=1,use_moe=False,
        use_engram=False,head_rank=16,head_tied_input=False)
    model=T64CSHybrid(cfg).cpu()
    model.eval()
    total_valid=0
    total_supervised=0
    total_ce=0.
    total_kd=0.
    count=0
    start=time.monotonic()
    with torch.no_grad():
        for span,row in zip(spans,rows):
            offset,end=span["start"],span["end"]
            n=end-offset
            x=torch.tensor(ids[offset:end-1],dtype=torch.long)[None,:]
            y=torch.tensor(ids[offset+1:end],dtype=torch.long)[None,:]
            # bytes -> numpy.asarray(..., bool) would silently produce ONE
            # truthy scalar, leaking every user token into the CE objective.
            # Decode every mask byte by explicit unsigned-byte buffer view.
            label_masks=np.frombuffer(flags[offset+1:end],dtype=np.uint8).astype(bool)
            if label_masks.shape!=(n-1,) or not np.isin(label_masks,[False,True]).all():
                raise ValueError("native C1 assistant mask readback geometry invalid")
            y[0,torch.from_numpy(~label_masks)]=-100
            teacher_targets=torch.zeros((1,n-1,258),dtype=torch.float32)
            eligible=torch.zeros((1,n-1),dtype=torch.bool)
            for k,abspos in enumerate(range(offset+1,end)):
                match=ref.get(abspos)
                if match is None:continue
                valid_position,qq=match
                teacher_targets[0,k]=torch.from_numpy(qq.copy())
                if valid_position:
                    if not flags[abspos] or ids[abspos]==0:
                        raise ValueError("synthetic target illegally mapped onto masked/EOS label")
                    eligible[0,k]=True
            logits,_=model(x)
            if not eligible.any():
                raise ValueError("source C1 record has no pilot byte target")
            loss,metrics=combined_assistant_ce_byte_kd(
               logits,y,teacher_targets,eligible,mapping,kd_weight=0.25)
            if not torch.isfinite(loss) or metrics["nonzero_kd_dose"]!=int(eligible.sum()):
                raise ValueError("C1 forward-only byte loss or dose mismatch")
            target_count=int((y!=-100).sum().item())
            total_supervised+=target_count
            total_valid+=int(eligible.sum())
            count+=1
            total_ce+=metrics["assistant_ce_nats"]*target_count
            total_kd+=metrics["byte_kd_nats"]*metrics["nonzero_kd_dose"]
    if total_valid!=int(valid.sum()) or count!=21 or total_supervised!=c1receipt[
       "assistant_target_positions"]:
        raise ValueError(f"C1 positions mismatch: actual_valid={total_valid}, expected_valid={int(valid.sum())}, docs={count}, supervised={total_supervised}, expected_supervised={c1receipt['assistant_target_positions']}")
    output={
        "schema":"tensor64-scoped-c1-real-ultra-student-forward-only-synthetic-targets-v1",
        "teacher_candidate_label":teacher,
        "evidence":"HOST_CPU_SCRATCH_RANDOM_WEIGHTS_SYNTHETIC_LOGP_ONLY",
        "real_teacher_full_logit_inference":False,
        "scoped_C1_training_approved":False,
        "source_data_fed_to_student_optimizer":False,
        "no_grad_no_backward":True,"optimizer_steps":0,"checkpoint_saved":False,
        "not_student_quality_metric":True,"GPU_used":False,
        "source_c1_manifest_sha256":c1receipt["manifest_sha256"],
        "synthetic_shard_sha256":sha(shard/"MANIFEST.json"),
        "model_source":"experiments.t64_quality.t64cs_hybrid.T64CSHybrid",
        "total_student_doc_records":count,
        "student_masked_supervised_labels_including_CE_EOL_EOS":total_supervised,
        "actual_byte_target_position_count":total_valid,
        "synthetic_CE_nats_per_supervised_token":total_ce/total_supervised,
        "synthetic_byte_KD_nats_per_eligible_position":total_kd/total_valid,
        "wall_seconds":round(time.monotonic()-start,3),
    }
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open("x") as f:json.dump(output,f,sort_keys=True,indent=2)
    if json.loads(out.read_text())!=output:
        raise IOError("smoke readback failed")
    print(json.dumps({"receipt":str(out),"sha256":sha(out),
                      "records":count,"mask_CE_labels":total_supervised,
                      "synthetic_byte_positions":total_valid,
                      "no_grad":True,"wall_seconds":output["wall_seconds"]}))

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--c1",type=Path,required=True)
    ap.add_argument("--models",type=Path,required=True)
    ap.add_argument("--synthetic-shard",type=Path,required=True)
    ap.add_argument("--teacher",type=str,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    run(a.c1,a.models,a.synthetic_shard,a.teacher,a.out)

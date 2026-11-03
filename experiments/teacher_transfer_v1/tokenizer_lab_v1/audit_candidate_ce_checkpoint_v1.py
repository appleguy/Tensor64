#!/usr/bin/env python3
"""Independent CPU checkpoint audit for the GPU2 candidate-shaped CE baseline.

Reads the owner-private Torch source checkpoint; validates original student ID,
geometry, optimizer and all output file SHA pins without CUDA/model inference.
It does not certify learned quality, actual quantized export or N64 fit.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8<<20),b""):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():raise FileExistsError("Independent checkpoint audit is write-once")
    import torch
    chk=args.source/"CANDIDATE_SHAPE_CE_PRIVATE.pt"
    receipt_path=args.source/"CANDIDATE_SHAPE_CE_RESULT.json"
    receipt=json.loads(receipt_path.read_text(encoding="utf-8"))
    ck_sha=sha(chk)
    result_sha=sha(receipt_path)
    if (ck_sha!=receipt["private_checkpoint_sha256"] or
        ck_sha!="ccb21aa450d149d5d90d81f16d1b97535d8e03cc50b4fbe59cdc67c32c14e782" or
        result_sha!="c65d9d2c1eaba4fc543341aec97b82409734725dd8076e8cb530592a05d7759b"):
        raise RuntimeError("Checkpoint / original result SHA drift")
    doc=torch.load(chk,map_location="cpu",weights_only=False)
    if (doc.get("tokenizer_sha256")!=receipt["student_tokenizer_original_sha256"] or
        doc.get("data_source_sha256")!=receipt["source_and_training_roles"]["original_source_sha256"] or
        doc.get("steps")!=3):
        raise RuntimeError("Source tokenizer/data/checkpoint run mismatch")
    cfg=doc.get("config")
    invariant={
        "vocab_size":16384,"d_model":512,"n_heads":8,"n_kv_heads":2,
        "head_dim":64,"n_physical_layers":4,"loops":4,
        "num_experts":32,"top_k":2,"use_moe":True,
        "use_engram":True,"engram_slots":131071,"engram_dim":256,
        "head_rank":128,"head_tied_input":True,
    }
    if any(cfg.get(k)!=v for k,v in invariant.items()):
        raise RuntimeError("Checkpoint geometry not candidate configuration")
    state=doc.get("model_state")
    if not isinstance(state,dict) or not state:
        raise RuntimeError("Missing original model weights")
    total_tensors=sum(int(v.numel()) for v in state.values())
    total_model_params=receipt["actual_parameter_count"]
    if abs(total_tensors-total_model_params)>512:
        raise RuntimeError("Checkpoint tensor count not matching trained model")
    groups={}
    for k,v in state.items():
        if not isinstance(v,torch.Tensor) or not bool(torch.isfinite(v).all().item()):
            raise RuntimeError("Nonfinite or unrecognized checkpoint tensor")
        family=("engram" if "engram" in k else
                "experts" if "experts" in k else
                "routers" if "routers" in k else
                "head" if "head" in k or "embedding" in k else "core")
        groups[family]=groups.get(family,0)+int(v.numel())
    if any(groups.get(g,0)==0 for g in ("engram","experts","routers","head","core")):
        raise RuntimeError("Saved checkpoint missing active component family")
    opt=doc.get("optimizer_state")
    if not isinstance(opt,dict) or not opt.get("state"):
        raise RuntimeError("Missing AdamW optimizer moments")
    steps=[]
    for st in opt["state"].values():
        v=st.get("step")
        if isinstance(v,torch.Tensor):
            steps.append(float(v.detach().cpu().item()))
    if not steps or max(steps)<3:
        raise RuntimeError("AdamW state never reached requested three CE steps")
    if not receipt.get("QAT_started_from_first_step") or any(
        not x.get("qat_int4_enabled") for x in receipt.get("train_steps",[])):
        raise RuntimeError("QAT training report does not cover every step")
    report={
        "schema":"sco396-candidate-shaped-CE-checkpoint-independent-CPU-audit-v1",
        "original_checkpoint_sha256":ck_sha,
        "original_receipt_sha256":result_sha,
        "original_checkpoint_bytes":chk.stat().st_size,
        "source_original_selected_tokenizer_sha256":doc["tokenizer_sha256"],
        "source_SFT_sample_sha256":doc["data_source_sha256"],
        "model_parameter_count_receipt":total_model_params,
        "checkpoint_state_tensor_elements":total_tensors,
        "checkpoint_tensor_group_elements":groups,
        "adamw_state_parameter_count":len(opt["state"]),
        "adamw_max_step":max(steps),
        "all_float_weight_tensors_finite":True,
        "all_expected_model_component_families_present":True,
        "geometry":invariant,
        "3_CE_steps_covered_and_QAT_enabled_in_live_forward":True,
        "QAT_master_weights_not_physically_INT4_packed":True,
        "resume_must_explicitly_enable_QAT_before_forward":True,
        "minimal_raw_4bit_weight_bytes_without_metadata":(total_model_params+1)//2,
        "minimal_raw_4bit_weight_MiB_without_metadata":round(
            ((total_model_params+1)//2)/1048576,4),
        "fits_unbanked_flat_64_MiB_before_metadata":
             (total_model_params+1)//2 <=64*1048576,
        "N64_actual_packed_rom_measured":False,
        "source_family_disjoint_inner_dev":
             receipt["source_family_disjoint_inner_dev"],
        "semantic_and_eval_lockbox_disjointness_proven":False,
        "teacher_KD_used":False,
        "model_quality_accepted":False,
        "GPU_used":False,"private_originals_unchanged":True,
        "audit_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    args.out.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(report,f,sort_keys=True,indent=2)
        f.write("\n")
    print("INDEPENDENT_CANDIDATE_CHECKPOINT_OK",json.dumps({
        "params":total_model_params,
        "adamw_max_step":max(steps),
        "int4_lower_MiB":report["minimal_raw_4bit_weight_MiB_without_metadata"],
        "fits_flat64MiB":report["fits_unbanked_flat_64_MiB_before_metadata"],
        "result_sha256":sha(args.out),
    },sort_keys=True),flush=True)

if __name__=="__main__":main()

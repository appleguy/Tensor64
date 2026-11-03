#!/usr/bin/env python3
"""SCO-396 GPU2 CE-only MoE32/Engram/QAT candidate-shape learning baseline.

Uses real T64CSHybrid, 16K original Mellum student tokens, independently named
TRAIN vs INNER_DEV source families, and verified local source module SHAs.
No teacher soft labels, no student-ID translation, no fake quality claim.
Not physical N64 evidence; native controls remain original EOS0/PAD1 only.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import gpu_projection as admission
import gpu2_mellum_ce_canary as ce

def sha(path):return ce.sha(path)
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def emit_json(path,doc):
    with path.open("x",encoding="utf-8") as f:
        json.dump(doc,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")

def eval_ce(torch,model,examples,device,limit=4):
    import torch.nn.functional as F
    model.eval()
    nats=0.
    count=0
    with torch.no_grad():
        for row in examples[:limit]:
            x,y=ce.fixed_batch(torch,[row],device)
            logits,aux=model(x)
            loss=F.cross_entropy(logits.float().reshape(-1,ce.VOCAB),
                    y.reshape(-1),ignore_index=-100,reduction="sum")
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite dev CE")
            nats+=float(loss.detach().cpu())
            count+=int((y!=-100).sum())
    model.train()
    return {"ce_nats_per_supervised_token":round(nats/count,7),
            "docs":min(limit,len(examples)),"positions":count}

def check_train_grads(model):
    names={}
    group_name=lambda k: (
        "engram" if "engram" in k else
        "experts" if "experts" in k else
        "router" if "routers" in k else
        "head" if "head" in k or "embedding" in k else "other")
    for name,p in model.named_parameters():
        g=p.grad
        if g is None:continue
        if not bool(g.isfinite().all().item()):
            raise RuntimeError(f"Nonfinite candidate parameter gradient: {name}")
        if bool(g.detach().abs().max().item()>0):
            names[group_name(name)]=names.get(group_name(name),0)+1
    if not names.get("head") or not names.get("other"):
        raise RuntimeError("Student head or neural core gradient absent")
    return names

def run(args):
    if os.name!="nt":raise RuntimeError("GPU2 CE baseline is native Windows CUDA only")
    if args.out.exists():raise FileExistsError("Never overwrite original output")
    if args.steps<1 or args.steps>4 or args.batch_size!=1:
        raise ValueError("Bounded candidate steps<=4, batch=1")
    train,dev,proof=ce.prepare(args.source,args.tokenizer)
    admission.GPU_INDEX=2
    admission.GPU_UUID=admission.GPU_UUIDS[2]
    ollama=ce.verify_idle_ollama()
    before=admission.gpu_preflight()
    before["idle_ollama_admission"]=ollama
    holder=f"t64-sco396-gpu2-candidateshape-{os.getpid()}"
    admission.atomic_lease("free",holder,"MoE Engram QAT CE only","SCO-396 independent GPU2 baseline")
    receipt=None
    failure=None
    start=time.monotonic()
    try:
        if not any(x.startswith(f"2\t{holder}\t") for x
                   in admission.LEASE.read_text(encoding="utf-8-sig").splitlines()):
            raise RuntimeError("Canonical GPU2 CAS readback missing")
        ce.ensure_ollama_still_idle(ollama)
        st=admission.gpu_state()
        foreign,_=admission.other_compute_users()
        if st["uuid"]!=admission.GPU_UUID or foreign or st["memory_used_mib"]>256:
            raise RuntimeError("GPU2 identity/foreign-owner/live headroom changed")
        os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"]=admission.GPU_UUID
        import torch
        import torch.nn.functional as F
        modules=ce.verify_model_snapshot()
        sys.path.insert(0,str(ce.SNAPSHOT_ROOT))
        from experiments.t64_quality.t64cs_hybrid import (
            T64CSConfig,T64CSHybrid,bf16_autocast)
        origin=Path(sys.modules[T64CSHybrid.__module__].__file__).resolve()
        if not origin.is_relative_to(ce.SNAPSHOT_ROOT):
            raise RuntimeError("Non-pinned model source imported")
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise RuntimeError("CUDA device isolation incorrect")
        torch.cuda.set_per_process_memory_fraction(.40,0)
        torch.set_num_threads(2)
        torch.manual_seed(20261103)
        random.seed(20261103)
        cfg=T64CSConfig(
           vocab_size=16384,d_model=512,
           n_heads=8,n_kv_heads=2,head_dim=64,
           max_seq_len=128,n_physical_layers=4,loops=4,
           shared_ffn_hidden=512,num_experts=32,
           expert_ffn_hidden=384,top_k=2,capacity_factor=1.5,
           use_moe=True,use_engram=True,
           engram_slots=131071,engram_dim=256,
           head_rank=128,head_tied_input=True,
           moe_route_source="current",
           moe_telemetry=False,
        )
        model=T64CSHybrid(cfg).cuda()
        model.enable_qat(True)
        model.train()
        model.collect_stats=False
        torch.cuda.synchronize()
        total_params=sum(p.numel() for p in model.parameters())
        opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.01)
        init_dev=eval_ce(torch,model,dev,torch.device("cuda"),limit=4)
        init_train=eval_ce(torch,model,train[:4],torch.device("cuda"),limit=4)
        rng=random.Random(20261103)
        steps=[]
        p0=next(model.parameters()).detach().clone()
        for k in range(args.steps):
            if time.monotonic()-start>150:raise TimeoutError("Bounded canary exceeded 150s")
            row=rng.choice(train)
            x,y=ce.fixed_batch(torch,[row],torch.device("cuda"))
            opt.zero_grad(set_to_none=True)
            with bf16_autocast(torch.device("cuda")):
                logits,aux=model(x)
            if logits.shape!=(1,ce.SEQ,ce.VOCAB):
                raise RuntimeError("Candidate source-ID head geometry invalid")
            loss=F.cross_entropy(logits.float().reshape(-1,ce.VOCAB),
                                 y.reshape(-1),ignore_index=-100)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite CE loss")
            loss.backward()
            groups=check_train_grads(model)
            total_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            if not torch.isfinite(total_norm):raise RuntimeError("Nonfinite gradient norm")
            opt.step()
            ce.ensure_ollama_still_idle(ollama)
            st=admission.gpu_state()
            if st["uuid"]!=admission.GPU_UUID:
                raise RuntimeError("GPU2 UUID changed under lease")
            rowreceipt={
                "step":k+1,"loss_nats":round(float(loss.detach().cpu()),7),
                "assisted_CE_targets":int((y!=-100).sum()),
                "native_EOS0_targets":int((y==0).sum()),
                "masked_nonassistant_and_padding":int((y==-100).sum()),
                "gradient_groups_nonzero":groups,
                "gradient_preclip_l2":round(float(total_norm.detach().cpu()),6),
                "gpu2_vram_mib":st["memory_used_mib"],
                "qat_int4_enabled":bool(model.qat_enabled),
            }
            steps.append(rowreceipt)
            print("GPU2_CANDIDATE_CE_STEP",json.dumps(rowreceipt,sort_keys=True),flush=True)
        final_dev=eval_ce(torch,model,dev,torch.device("cuda"),limit=4)
        final_train=eval_ce(torch,model,train[:4],torch.device("cuda"),limit=4)
        torch.cuda.synchronize()
        changed=not torch.equal(p0,next(model.parameters()).detach())
        if not changed:raise RuntimeError("No candidate training parameter update")
        args.out.mkdir(parents=True,mode=0o700)
        chk=args.out/"CANDIDATE_SHAPE_CE_PRIVATE.pt"
        torch.save({
            "architecture":"T64CSHybrid",
            "config":asdict(cfg),
            "tokenizer_sha256":ce.TOKENIZER_SHA,
            "data_source_sha256":ce.SOURCE_SHA,
            "model_state":model.state_dict(),
            "optimizer_state":opt.state_dict(),
            "seed":20261103,"steps":args.steps,
        },chk)
        # Readback through safe tensor/payload shape, no private checkpoint in Git.
        ck=torch.load(chk,map_location="cpu",weights_only=False)
        if ck["tokenizer_sha256"]!=ce.TOKENIZER_SHA or len(ck["model_state"])!=len(model.state_dict()):
            raise RuntimeError("Checkpoint source geometry readback mismatch")
        receipt={
          "schema":"sco396-gpu2-moe32-loop4-engram-qat-CE-v1",
          "host":"WRX80 native Windows GPU2 RTX3090",
          "source_and_training_roles":proof,
          "pinned_model_source_module_shas":modules,
          "student_tokenizer_original_sha256":ce.TOKENIZER_SHA,
          "geometry":asdict(cfg),
          "actual_parameter_count":total_params,
          "architecture_shape":"4 physical shared blocks 4 loops, MoE32 top2, hashed engram131071x256x2, INT4 QAT, tied rank128 student native 16K head",
          "QAT_started_from_first_step":True,
          "candidate_eval_inner_dev_initial":init_dev,
          "candidate_eval_inner_dev_final":final_dev,
          "candidate_eval_train_initial":init_train,
          "candidate_eval_train_final":final_train,
          "train_steps":steps,
          "model_parameters_changed":True,
          "GPU2_peak_reserved_mib":round(torch.cuda.max_memory_reserved()/1048576,2),
          "GPU2_peak_allocated_mib":round(torch.cuda.max_memory_allocated()/1048576,2),
          "private_checkpoint_sha256":sha(chk),
          "private_checkpoint_bytes":chk.stat().st_size,
          "teacher_logits_received":False,
          "teacher_KD_loss_weight":0,
          "model_quality_accepted":False,
          "source_family_disjoint_inner_dev":True,
          "semantic_disjointness_and_lockbox_accepted":False,
          "native_student_extra_control_IDs_qualified":False,
          "physical_N64_binary_verified":False,
          "raw_training_evaluation_text_omitted_from_receipt":True,
          "source_and_checkpoint_private_through_2026_11_30":True,
          "wall_s":round(time.monotonic()-start,2),
          "finished_utc":now(),
        }
    except BaseException as exc:
        failure={"type":type(exc).__name__,"message":str(exc)[:800],
                 "wall_s":round(time.monotonic()-start,2),"utc":now()}
    finally:
        admission.atomic_lease(holder,"free","SCO-396 candidate CE finished","")
    lease_free=any(x.startswith("2\tfree\t") for x in
                   admission.LEASE.read_text(encoding="utf-8-sig").splitlines())
    if not lease_free:raise RuntimeError("GPU2 CAS lease was not released")
    if failure:
        args.out.mkdir(parents=True,exist_ok=True)
        emit_json(args.out/"FAILURE_SCO396_CANDIDATE.json",{
            "schema":"gpu2-candidate-shape-CE-failed-v1",
            "failure":failure,"gpu2_lease_released":lease_free})
        raise RuntimeError("GPU2 candidate CE failure: "+str(failure))
    receipt["gpu2_lease_released"]=True
    emit_json(args.out/"CANDIDATE_SHAPE_CE_RESULT.json",receipt)
    print("GPU2_CANDIDATE_SHAPE_CE_DONE",json.dumps({
      "steps":len(receipt["train_steps"]),
      "parameters":receipt["actual_parameter_count"],
      "dev_initial":init_dev["ce_nats_per_supervised_token"],
      "dev_final":final_dev["ce_nats_per_supervised_token"],
      "gpu_peak_reserved_mib":receipt["GPU2_peak_reserved_mib"],
      "result_sha256":sha(args.out/"CANDIDATE_SHAPE_CE_RESULT.json"),
      "checkpoint_sha256":receipt["private_checkpoint_sha256"],
    },sort_keys=True),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=3)
    p.add_argument("--batch-size",type=int,default=1)
    run(p.parse_args())
if __name__=="__main__":main()

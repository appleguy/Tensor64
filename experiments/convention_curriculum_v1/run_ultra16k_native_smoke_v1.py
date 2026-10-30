#!/usr/bin/env python3
"""Native Windows T64CS 16K student *integration smoke*, not curriculum training.

Executes exact existing T64CSHybrid forward, DocumentMaskedSamplerV2 masked
training batches, true assistant-only CE gradients and AdamW steps. Source
pilot remains UNCLEAN. Creates only a test receipt, no checkpoint or promotion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

from experiments.t64_quality.t64cs_hybrid import T64CSConfig,T64CSHybrid,bf16_autocast
from experiments.t64_quality.document_masked_sampler_v2 import masked_next_token_nll
from experiments.convention_curriculum_v1.ultra16k_native_sft_v1 import (
    Ultra16kTrainSampler,verify_native_root)


def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(1<<20),b""):
            digest.update(part)
    return digest.hexdigest()


def gpu1_check():
    if sys.platform!="win32":
        raise RuntimeError("CUDA lane requested outside Windows")
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="1":
        raise RuntimeError("CUDA smoke requires CUDA_VISIBLE_DEVICES=1 (physical GPU1 only)")
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("isolated GPU1 CUDA visibility unavailable")
    usage=subprocess.check_output(["nvidia-smi","-i","1","--query-gpu=memory.used",
                                    "--format=csv,noheader,nounits"],text=True,timeout=20)
    mem=int(usage.strip())
    if mem>1500:
        raise RuntimeError(f"GPU1 busy ({mem} MiB): preserving other agents")


def finite(value):
    if not torch.isfinite(value).all():
        raise RuntimeError("nonfinite training value")


def run(args):
    if not 1<=args.steps<=4 or not 1<=args.batch_size<=8:
        raise ValueError("only a bounded integration smoke is authorized")
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError("smoke receipt output must not already exist")
    if args.device=="cuda":
        gpu1_check()
    device=torch.device("cuda" if args.device=="cuda" else "cpu")
    proof=verify_native_root(args.root)
    torch.manual_seed(20261030)
    torch.set_num_threads(min(torch.get_num_threads(),4))
    seq=64
    sampler=Ultra16kTrainSampler(args.root,seq_len=seq,seed=20261030,
                                allow_unclean_smoke=True)
    cfg=T64CSConfig(
        vocab_size=16384,
        d_model=32,n_heads=2,n_kv_heads=1,head_dim=16,
        max_seq_len=128,
        n_physical_layers=1,loops=2,shared_ffn_hidden=64,
        num_experts=2,expert_ffn_hidden=32,top_k=1,
        use_moe=False,use_engram=False,
        head_rank=16,head_tied_input=False,
    )
    model=T64CSHybrid(cfg).to(device)
    model.train()
    # Keep QAT disabled during the first gradient step to isolate the
    # serialization + loss contract; then check optional QAT in second step.
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    result={
        "schema":"tensor64-ultra16k-native-student-smoke-v1",
        "status":"RUNNING","no_checkpoints_saved":True,
        "native_host":sys.platform, "device":str(device),
        "source_data_status":"TRAIN-only UNCLEAN reference, no heldout",
        "not_a_student_quality_experiment":True,
        "training_ready":False,"source_approval_granted":False,
        "model_class":type(model).__name__,
        "sampler_class":type(sampler.sampler).__name__,
        "actual_model_vocab":cfg.vocab_size,"loops":cfg.loops,
        "native_manifest_sha256":proof["native_manifest_sha256"],
        "student_source_module_hashes":{
            "model":sha(Path(sys.modules[T64CSHybrid.__module__].__file__)),
            "sampler":sha(Path(sys.modules[masked_next_token_nll.__module__].__file__)),
        },
        "steps":[]}
    started=time.monotonic()
    changed=0
    first_param=next(model.parameters())
    initial=first_param.detach().clone()
    total_targets=0
    total_eos_targets=0
    for step in range(args.steps):
        if step>0:
            model.enable_qat(True)
        x,y,left,n=sampler.batch_with_count(args.batch_size,device)
        if x.shape!=(args.batch_size,seq) or y.shape!=x.shape:
            raise AssertionError("native batch shape mismatch")
        if left.shape[0]!=args.batch_size or int(x.max())>=16384:
            raise AssertionError("wrong native vocab or left context")
        if n<=0 or n!=int((y!=-100).sum().item()):
            raise AssertionError("assistant loss mask not consumed")
        if not torch.any(y==-100):
            raise AssertionError("no user/padding losses masked")
        eos_targets=int(((y==0)&(y!=-100)).sum().item())
        total_eos_targets+=eos_targets
        total_targets+=n
        opt.zero_grad(set_to_none=True)
        with bf16_autocast(device):
            logits,aux=model(x,left_ctx=left)
        if logits.shape!=(args.batch_size,seq,16384):
            raise AssertionError("model 16K head incompatible with native data")
        loss=masked_next_token_nll(logits,y)
        finite(loss)
        # Proof that the actual loss consumes the assistant-only mask and
        # ignores arbitrary changes to logits at user or padding positions.
        with torch.no_grad():
            altered=logits.detach().float().clone()
            altered[y==-100]=altered[y==-100]+100.0
            ignored=masked_next_token_nll(altered,y)
            if not torch.allclose(ignored,loss.detach(),atol=1e-4,rtol=1e-4):
                raise AssertionError("masked logits unexpectedly alter loss")
            full_unmasked_count=int(y.numel())
            if n>=full_unmasked_count:
                raise AssertionError("masked non-assistant targets missing")
        loss.backward()
        gradients=[p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or not any(torch.any(g.abs()>0).item() for g in gradients):
            raise AssertionError("no student gradients reached parameters")
        for grad in gradients:
            finite(grad)
        opt.step()
        result["steps"].append({"step":step+1,
                "mean_assistant_ce":float(loss.detach().cpu()),
                "valid_targets":n,"masked_non_assistant":full_unmasked_count-n,
                "eos_targets":eos_targets,"qat_enabled":bool(model.qat_enabled),
                "nonzero_gradients":True,
                "ignore_index_loss_invariance":True})
    changed=bool(torch.any(first_param.detach()!=initial).item())
    if not changed:
        raise RuntimeError("model parameters did not update from masked assistant targets")
    result.update(status="PASSED",total_supervised_positions=total_targets,
                  eos_label_positions=total_eos_targets,
                  parameter_update_verified=changed,
                  wall_s=round(time.monotonic()-started,3),
                  independent_selection_or_confirmation_quality_measured=False)
    if args.device=="cuda":
        torch.cuda.synchronize()
        result["cuda_peak_reserved_mib"]=round(torch.cuda.max_memory_reserved()/1048576,1)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as dst:
        json.dump(result,dst,indent=2)
        dst.write("\n")
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--batch-size",type=int,default=4)
    parser.add_argument("--steps",type=int,default=2)
    args=parser.parse_args()
    report=run(args)
    print(json.dumps({"smoke_status":report["status"],
        "hardware":report["device"],"steps":len(report["steps"]),
        "assistant_targets":report["total_supervised_positions"],
        "eos_targets":report["eos_label_positions"],
        "parameter_update_verified":report["parameter_update_verified"],
        "receipt":str(args.out)}))


if __name__=="__main__":
    main()

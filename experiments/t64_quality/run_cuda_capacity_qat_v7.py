#!/usr/bin/env python3
"""Native WRX80 CUDA-only aggressive capacity/MoE/Engram/QAT pilot queue.

Waits for v6 (after v5 and G10/G11). Strict source checksums, model geometry,
GPU/inference admission and create-only checkpoints. All studies matched 20k
steps x 8192 learning tokens, same 8k tokenizer and source weights.
Larger 80k+ budgets must be separately admitted after data diversity audit.
"""
from __future__ import annotations
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

import run_streamed_groups_windows_overnight as B
if str(B.REPO) not in sys.path:
    sys.path.insert(0,str(B.REPO))

ROOT=B.R/"runs"/"cuda_large_capacity_moe_qat_20261013_v7"
PRIOR=B.R/"runs"/"cuda_asymmetric_depth18_20261012_v6"/"events.jsonl"
BASE=dict(B.BASE,n_groups=2,n_physical_layers=2,loops=3,
          shared_ffn_hidden=1792,core_resident=False,
          kv_share_loops=True,use_moe=False,use_engram=False)
ARMS=(
 ("Q50_dense_control",dict(BASE),0.50),
 ("Q75_dense_control",dict(BASE),0.75),
 ("M16_top2_h256",dict(BASE,use_moe=True,shared_ffn_hidden=384,
        num_experts=16,expert_ffn_hidden=256,top_k=2,
        route_mode="per_layer",capacity_factor=1.5),0.75),
 ("M32_top2_h256",dict(BASE,use_moe=True,shared_ffn_hidden=384,
        num_experts=32,expert_ffn_hidden=256,top_k=2,
        route_mode="per_layer",capacity_factor=1.5),0.75),
 ("M8_top1_h512",dict(BASE,use_moe=True,shared_ffn_hidden=384,
        num_experts=8,expert_ffn_hidden=512,top_k=1,
        route_mode="per_layer",capacity_factor=1.5),0.75),
 ("M32_top2_h128",dict(BASE,use_moe=True,shared_ffn_hidden=384,
        num_experts=32,expert_ffn_hidden=128,top_k=2,
        route_mode="per_layer",capacity_factor=1.5),0.75),
 ("E131k_dim32",dict(BASE,use_engram=True,engram_slots=131071,
        engram_dim=32),0.75),
 ("D640_ff2304",dict(BASE,d_model=640,n_heads=10,
        shared_ffn_hidden=2304),0.75),
 ("GQA_KV1",dict(BASE,n_kv_heads=1),0.75)
)
PRIOR_ARMS=("C12_2x2x3_control","C18_2x2x4plus5",
            "C18_2x2x4plus5_reinject")
PHASES=(("canary",48,98304),("study",20000,163840000))

def validate():
    from experiments.t64_quality.t64cs_hybrid import T64CSConfig,footprint_report
    seen=set()
    for name,cfg,qat in ARMS:
        if name in seen or not 0.20<=qat<=0.90:
            raise ValueError("nonunique arm or unsupported QAT fraction")
        seen.add(name)
        c=T64CSConfig(**cfg)
        f=footprint_report(c)
        if not (c.n_steps==12 and c.kv_share_loops and
                f["rdram"]["kv_bytes_ctx256"]<=262144 and
                f["cart_sdram_bytes"]<64_000_000):
            raise ValueError("model exceeds N64 ROM/KV/steps admission: "+name)
        if c.use_moe and (c.top_k>c.num_experts or
            f["pi_stream"]["expert_loads_per_token"]>8):
            raise ValueError("MoE expert load count exceeds supported pilot")
        if c.use_engram and f["microsd"]["engram_bytes"]>32_000_000:
            raise ValueError("Engram exceeds SD tier pilot cap")
    if ARMS[0][1]!=ARMS[1][1]:
        raise ValueError("QAT 50/75 must share exact model architecture")

def wait_v6():
    deadline=time.monotonic()+7*24*3600
    while True:
        if not PRIOR.exists() or PRIOR.is_symlink():
            raise RuntimeError("prior v6 queue journal unavailable/redirected")
        entries=PRIOR.read_text().splitlines()
        event=json.loads(entries[-1]).get("event") if entries else None
        if event=="SERIES_HALTED":
            raise RuntimeError("v6 failed, v7 CUDA forbidden")
        if event=="SERIES_COMPLETE":
            for name in PRIOR_ARMS:
                for phase,steps,tokens in PHASES:
                    root=PRIOR.parent/(phase+"_"+name)
                    j=json.loads((root/"receipt.json").read_text())
                    if (j.get("state")!="COMPLETE" or j.get("steps")!=steps or
                        j.get("tokens")!=tokens or
                        B.sha(root/"final.pt")!=j.get("final_sha256") or
                        B.sha(root/"latest.pt")!=j.get("latest_sha256")):
                        raise RuntimeError("v6 predecessor source/checkpoint failed: "+name)
            return
        if time.monotonic()>deadline:
            raise RuntimeError("v7 wait >7d; never run without fresh admission")
        time.sleep(90)

def stage(name,cfg,phase,qat_frac,pins,emit):
    steps=48 if phase=="canary" else 20000
    batch=8
    accum=1 if phase=="canary" else 4
    seq=256
    budget=steps*batch*accum*seq
    dst=ROOT/(phase+"_"+name)
    if dst.exists() or dst.is_symlink():
        raise RuntimeError("create-only output dir occupied: "+str(dst))
    B.preflight()
    dst.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(B.PERSONA,dst/"train_persona.bin")
    if B.sha(dst/"train_persona.bin")!=pins["persona_sha256"]:
        raise RuntimeError("persona input differs from pinned training source")
    argv=[sys.executable,"-u",str(B.REPO/"experiments"/"t64_quality"/"train_t64cs.py"),
       "--data-dir",str(B.DATA),"--save-dir",str(dst),"--device","cuda",
       "--arch",json.dumps(cfg,sort_keys=True),"--steps",str(steps),
       "--batch-size",str(batch),"--grad-accum",str(accum),
       "--seq-len",str(seq),"--lr","0.0006","--min-lr-frac","0.1",
       "--weight-decay","0.1","--seed","1996",
       "--mix","fineweb=0.45,tinystories=0.20,instruct=0.33,persona=0.02",
       "--warmup",str(min(1000,max(10,steps//10))),
       "--qat-start-frac",str(qat_frac),
       "--log-every","8" if phase=="canary" else "250",
       "--val-every","48" if phase=="canary" else "2000",
       "--val-seqs","8" if phase=="canary" else "64",
       "--ckpt-every",str(steps),
       "--persona-samples","1","--persona-max-new-tokens",
       "16" if phase=="canary" else "64",
       "--no-resume"]
    receipt={"schema":"t64-serialized-private-CUDA-capacity-QAT-v7",
       "state":"RUNNING","arm":name,"phase":phase,
       "architecture":cfg,"qat_start_fraction":qat_frac,
       "source_pins":pins,"argv":argv,"steps_expected":steps,
       "tokens_expected":budget,"started_epoch":time.time(),
       "release_authorized":False,
       "validation_source_disjoint_proven":False,
       "max_24GB_VRAM_and_serving_guard":True}
    (dst/"receipt.json").write_text(json.dumps(receipt,indent=2))
    env=os.environ.copy()
    env.update(OMP_NUM_THREADS="5",MKL_NUM_THREADS="5",PYTHONPATH=str(B.REPO))
    emit("TRAIN_START",arm=name,phase=phase,gpu=B.gpu())
    with (dst/"train.log").open("x") as f:
        p=subprocess.run(argv,cwd=B.REPO,env=env,stdout=f,stderr=subprocess.STDOUT)
    receipt["exit_code"]=p.returncode
    receipt["end_epoch"]=time.time()
    if p.returncode==0:
        latest=dst/"latest.pt"
        final=dst/"final.pt"
        progress=json.loads((dst/"progress.json").read_text())
        if not (latest.is_file() and final.is_file() and
                progress.get("step")==steps and
                progress.get("tokens_seen")==budget and progress.get("qat") is True):
            receipt["state"]="FAIL_METADATA"
        else:
            receipt.update(state="COMPLETE",steps=steps,tokens=budget,
                           final_sha256=B.sha(final),latest_sha256=B.sha(latest),
                           progress=progress)
    else:
        receipt["state"]="FAIL_TRAIN"
    (dst/"receipt.json").write_text(json.dumps(receipt,indent=2))
    emit("TRAIN_FINISHED",arm=name,phase=phase,state=receipt["state"],gpu=B.gpu())
    if receipt["state"]!="COMPLETE":
        raise RuntimeError("stage not admitted: "+name+" "+phase)
    return receipt

def main():
    validate()
    if sys.platform!="win32":
        raise RuntimeError("CUDA training only on native Windows WRX80")
    if ROOT.exists() or ROOT.is_symlink():
        raise RuntimeError("v7 create-only root occupied; never duplicate queue")
    if subprocess.check_output(["git","-C",str(B.REPO),"branch",
         "--show-current"],text=True).strip()!="main":
        raise RuntimeError("main-only gate")
    ROOT.mkdir(parents=True,exist_ok=False)
    with (ROOT/"events.jsonl").open("x",buffering=1) as f:
        def emit(event,**fields):
            f.write(json.dumps(dict(time_epoch=time.time(),event=event,**fields))+"\n")
        emit("WAIT_V6_CHECKPOINTS",order=[name for name,_,_ in ARMS],
             phases=[p for p,_,_ in PHASES],training_host="native Windows CUDA")
        try:
            wait_v6()
            B.preflight()
            pins=B.sources()
            emit("V6_COMPLETE_PINS_VERIFIED",pins=pins)
            for name,cfg,qat in ARMS:
                for phase,_,_ in PHASES:
                    receipt=stage(name,cfg,phase,qat,pins,emit)
                    emit("ARM_VERIFIED",arm=name,phase=phase,
                         final_sha256=receipt["final_sha256"])
            emit("SERIES_COMPLETE",longer_mature_training_requires_diverse_data=True)
        except BaseException as exc:
            emit("SERIES_HALTED",reason=repr(exc))
            raise

if __name__=="__main__":
    main()

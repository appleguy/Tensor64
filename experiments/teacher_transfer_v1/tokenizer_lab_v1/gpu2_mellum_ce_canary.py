#!/usr/bin/env python3
"""SCO-396 one-shot native-Windows GPU2 CE-only research canary.

Uses the real Tensor64 T64CSHybrid, original selected Mellum 16K student IDs,
real (private, UNCLEAN) assistant outputs and source-separated INNER_DEV.
This is NOT a faithful N64 model-quality result or a teacher/CE+KD experiment.
The only CUDA owner is an exact canonical exclusive-file CAS lease holder.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import subprocess
from urllib.request import urlopen

import gpu_projection as admission

SOURCE_SHA="33047ee54a66c47bba9b574202de3a487f38eddf0e2227100c2bbd1414322c94"
TOKENIZER_SHA="cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582"
TRAIN_SOURCES=("smol-magpie-ultra-short","smol-contraints")
INNER_DEV_SOURCES=("openhermes-50k","everyday-conversations")
EOS=0
PAD=1
VOCAB=16384
SEQ=96
SNAPSHOT_ROOT=Path(r"F:\Tensor64\teacher_candidates\t64-sco396-gpu2-ce-source-snapshot-20261103")
SNAPSHOT_FILES={
  "t64cs_hybrid.py":"cbdb21af61ca5c1335f5d8978383ca20d64e3f59967f267fb0345431e06732b1",
  "model.py":"0dbd63994c330de2912b5b2b55318ebc2fe899c7b53071d6753307153aec8cd0",
  "moe_lookahead.py":"8d2e0dfb47524121bb67c68bbdd2bc0bbb7e4c26c4623b2dd6ee6d3c88126ab0",
}

def sha(path):
    d=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            d.update(b)
    return d.hexdigest()

def verify_model_snapshot():
    """Validate task-local copied source, not a model-weight checkpoint."""
    result={}
    for name,expected in SNAPSHOT_FILES.items():
        path=SNAPSHOT_ROOT/"experiments"/"t64_quality"/name
        actual=sha(path)
        if actual!=expected:
            raise RuntimeError(f"Model module changed: {name}")
        result[name]=actual
    if (not (SNAPSHOT_ROOT/"experiments"/"__init__.py").is_file() or
        not (SNAPSHOT_ROOT/"experiments"/"t64_quality"/"__init__.py").is_file()):
        raise RuntimeError("Local source package identity incomplete")
    return result

def prepare(source, tokenizer_path, train_count=16, dev_count=12):
    if sha(source)!=SOURCE_SHA or sha(tokenizer_path)!=TOKENIZER_SHA:
        raise ValueError("Private source/student original SHA drift")
    import tokenizers
    tok=tokenizers.Tokenizer.from_file(str(tokenizer_path))
    if tok.get_vocab_size(with_added_tokens=True)!=VOCAB:
        raise ValueError("Wrong untrained 16K student tokenizer")
    # One complete user-assistant exchange per original TRAIN conversation.
    # Later turns remain in the immutable original and are not silently trained.
    groups={name:[] for name in TRAIN_SOURCES+INNER_DEV_SOURCES}
    by_digest=set()
    malformed=Counter()
    for raw in source.open("r",encoding="utf-8"):
        if not raw.strip():
            continue
        row=json.loads(raw)
        group=row.get("source")
        if group not in groups:
            continue
        messages=row.get("messages")
        if (not isinstance(messages,list) or len(messages)<2 or
            messages[0].get("role")!="user" or messages[1].get("role")!="assistant" or
            not isinstance(messages[0].get("content"),str) or
            not isinstance(messages[1].get("content"),str)):
            malformed["missing_first_pair"]+=1
            continue
        user=messages[0]["content"]
        answer=messages[1]["content"]
        if len(user)<6 or len(answer)<20 or len(user)>210 or len(answer)>220:
            malformed["length"]+=1
            continue
        # Delimiters are ordinary student source bytes for this historical EOS0/PAD1
        # tokenizer, not invented dedicated BOS/role/EOT/think token IDs.
        prefix="User: "+user+"\nAssistant: "
        pids=tok.encode(prefix,add_special_tokens=False).ids
        aids=tok.encode(answer,add_special_tokens=False).ids
        ids=pids+aids+[EOS]
        if len(ids)<12 or len(ids)-1>SEQ or len(aids)<5:
            malformed["token_budget"]+=1
            continue
        if any((k<2 or k>=VOCAB) for k in pids+aids):
            raise ValueError("Ordinary content used special or bad student ID")
        if tok.decode(pids+aids,skip_special_tokens=False)!=prefix+answer:
            raise ValueError("Student tokenizer full UTF-8 byte preservation failed")
        digest=hashlib.sha256((user+"\0"+answer).encode("utf-8")).hexdigest()
        if digest in by_digest:
            malformed["duplicate_exact"]+=1
            continue
        by_digest.add(digest)
        x=ids[:-1]+[PAD]*(SEQ-(len(ids)-1))
        y=[-100]*SEQ
        supervised=len(aids)+1
        first=len(pids)-1
        y[first:first+supervised]=ids[len(pids):]
        if (len(y)!=SEQ or len(x)!=SEQ or
            sum(v!=-100 for v in y)!=supervised or
            y[first+supervised-1]!=EOS or
            any(v==PAD for v in y if v!=-100)):
            raise AssertionError("EOS/assistant-only CE mask contract violated")
        groups[group].append({"x":x,"y":y,"digest":digest,
                              "supervised":supervised,"source":group})
    rng=random.Random(20261103)
    for name,rows in groups.items():
        rows.sort(key=lambda r:r["digest"])
        rng.shuffle(rows)
    train=groups["smol-magpie-ultra-short"][:max(1,train_count//2)]
    train+=groups["smol-contraints"][:train_count-len(train)]
    dev=groups["openhermes-50k"][:dev_count]
    if len(train)!=train_count or len(dev)!=dev_count:
        raise ValueError("Not enough short examples per source: "+repr({k:len(v) for k,v in groups.items()})+"; skipped="+repr(dict(malformed)))
    if (set(r["digest"] for r in train)&set(r["digest"] for r in dev) or
        set(r["source"] for r in train)&set(r["source"] for r in dev)):
        raise AssertionError("TRAIN/INNER_DEV source or example leakage")
    proof={
      "original_source_sha256":SOURCE_SHA,
      "student_tokenizer_sha256":TOKENIZER_SHA,
      "train_role":"source-original-TRAIN, owner-authorized private UNCLEAN canary",
      "inner_dev_role":"held out of this canary TRAIN, original-source TRAIN but distinct named family; NOT locked evaluation",
      "train_source_families":dict(Counter(r["source"] for r in train)),
      "inner_dev_source_families":dict(Counter(r["source"] for r in dev)),
      "train_doc_sha256":hashlib.sha256("".join(sorted(r["digest"] for r in train)).encode()).hexdigest(),
      "inner_dev_doc_sha256":hashlib.sha256("".join(sorted(r["digest"] for r in dev)).encode()).hexdigest(),
      "train_examples":len(train),"inner_dev_examples":len(dev),
      "train_targets":sum(r["supervised"] for r in train),
      "inner_dev_targets":sum(r["supervised"] for r in dev),
      "skipped_counts":dict(malformed),
      "EOS_ID":EOS,"PAD_ID":PAD,"student_vocab":VOCAB,"sequence_length":SEQ,
      "role_markers":"ordinary encoded bytes User:/Assistant:; no new dedicated special IDs",
      "original_source_rights_and_semantic_lockbox_proven":False,
      "output_released_or_admitted_for_distribution":False,
    }
    return train,dev,proof

def fixed_batch(torch,records,device):
    x=torch.tensor([r["x"] for r in records],device=device,dtype=torch.long)
    y=torch.tensor([r["y"] for r in records],device=device,dtype=torch.long)
    if int((y!=-100).sum())<=0:
        raise ValueError("Empty masked assistant target")
    return x,y

def scalar_eval(torch,model,examples,device):
    import torch.nn.functional as F
    model.eval()
    total=0.0
    count=0
    with torch.no_grad():
        for start in range(0,len(examples),2):
            x,y=fixed_batch(torch,examples[start:start+2],device)
            logits,_=model(x)
            logits=logits.float()
            loss=F.cross_entropy(logits.reshape(-1,VOCAB),
                                 y.reshape(-1),ignore_index=-100,
                                 reduction="sum")
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite heldout CE")
            total+=float(loss)
            count+=int((y!=-100).sum())
    model.train()
    return round(total/count,7)

def verify_idle_ollama():
    """Permit only a documented idle Ollama daemon, not a busy foreign GPU process.

    Ollama may register a 2 MiB WDDM context on every GPU with zero loaded
    models. A real CUDA process or an Ollama API reporting a model still blocks.
    Recheck after lease and after each train step.
    """
    busy,_=admission.other_compute_users()
    if not busy:
        return {"ollama_seen":False,"models_loaded":0}
    if any(row.get("name")!="ollama.exe" or
           row.get("reported_allocation","").lower() not in ("[n/a]","n/a")
           for row in busy):
        raise RuntimeError(f"Foreign CUDA process is not idle Ollama: {busy}")
    pids=sorted({int(row["pid"]) for row in busy})
    if len(pids)!=1:
        raise RuntimeError("Expected at most one idle Ollama daemon")
    pid=pids[0]
    result=subprocess.run(["pwsh","-NoLogo","-NoProfile","-NonInteractive",
        "-Command",f'(Get-CimInstance Win32_Process -Filter "ProcessId={pid}").ExecutablePath'],
        capture_output=True,text=True,timeout=12,check=True)
    path=result.stdout.strip().replace("/","\\").lower()
    if not path.endswith(r"\programs\ollama\ollama.exe"):
        raise RuntimeError(f"Unrecognized Ollama process identity pid={pid}")
    try:
        with urlopen("http://127.0.0.1:11434/api/ps",timeout=3) as response:
            running=json.loads(response.read(1<<16).decode("utf-8"))
    except Exception as e:
        raise RuntimeError("Cannot prove Ollama has zero resident models") from e
    models=running.get("models")
    if not isinstance(models,list) or models:
        raise RuntimeError("Ollama model active; GPU2 not admitted")
    # In-process, task-specific classification only, never changing shared
    # gpu_projection.py's stronger default exclusion.
    admission.WDDM_GUI_NAMES=admission.WDDM_GUI_NAMES|frozenset({"ollama.exe"})
    return {"ollama_seen":True,"ollama_pid":pid,"models_loaded":0,
            "checked_image_suffix":r"\Programs\Ollama\ollama.exe",
            "classification":"idle WDDM-context only, not compute ownership"}

def ensure_ollama_still_idle(expected):
    if not expected.get("ollama_seen"):
        return
    with urlopen("http://127.0.0.1:11434/api/ps",timeout=3) as response:
        d=json.loads(response.read(1<<16).decode("utf-8"))
    if d.get("models")!=[]:
        raise RuntimeError("Ollama loaded a model during GPU2 lease")
    busy,_=admission.other_compute_users()
    foreign=[row for row in busy if not (
        row.get("pid")==str(os.getpid()) and
        row.get("name") in ("python.exe","python3.12.exe")
    )]
    if foreign:
        raise RuntimeError(f"New foreign compute owner during GPU2 lease: {foreign}")

def run(args):
    if os.name!="nt":
        raise RuntimeError("Native Windows only")
    if args.steps<1 or args.steps>16 or args.batch_size<1 or args.batch_size>4:
        raise ValueError("Bounded GPU2 canary steps <=16, batch <=4")
    if args.output_dir.exists():
        raise FileExistsError("One-shot experiment output directory already exists")
    train,dev,proof=prepare(args.source,args.tokenizer)
    if args.preflight_only:
        print("GPU2_CE_SOURCE_PREFLIGHT_OK",json.dumps(proof,sort_keys=True),flush=True)
        return
    admission.GPU_INDEX=2
    admission.GPU_UUID=admission.GPU_UUIDS[2]
    ollama=verify_idle_ollama()
    hardware=admission.gpu_preflight()
    hardware['idle_ollama_admission']=ollama
    holder=f"t64-sco396-gpu2-mellum-ce-{os.getpid()}"
    admission.atomic_lease("free",holder,"native CUDA CE-only research canary",
                           "SCO-396 Mellum student; independent GPU2")
    succeeded=False
    receipt={}
    try:
        # The lease and an immediate post-acquisition recheck must both hold.
        if not any(line.startswith(f"2\t{holder}\t") for line in
                   admission.LEASE.read_text(encoding="utf-8-sig").splitlines()):
            raise RuntimeError("Lease holder failed readback")
        ensure_ollama_still_idle(ollama)
        state=admission.gpu_state()
        busy,_=admission.other_compute_users()
        if state["uuid"]!=admission.GPU_UUID or state["memory_used_mib"]>256 or busy:
            raise RuntimeError("GPU2 ownership or physical occupancy changed")
        os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"]=admission.GPU_UUID
        import torch
        import torch.nn.functional as F
        local_model_hashes=verify_model_snapshot()
        sys.path.insert(0,str(SNAPSHOT_ROOT))
        from experiments.t64_quality.t64cs_hybrid import T64CSConfig,T64CSHybrid
        model_source_path=Path(sys.modules[T64CSHybrid.__module__].__file__).resolve()
        if not model_source_path.is_relative_to(SNAPSHOT_ROOT):
            raise RuntimeError("Model source unexpectedly loaded from shared checkout")
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise RuntimeError("CUDA device isolation failed")
        device=torch.device("cuda:0")
        torch.cuda.set_per_process_memory_fraction(.16,device=0)
        torch.set_num_threads(2)
        torch.manual_seed(20261103)
        cfg=T64CSConfig(vocab_size=VOCAB,d_model=64,n_heads=2,
            n_kv_heads=1,head_dim=32,max_seq_len=128,n_physical_layers=1,
            loops=2,shared_ffn_hidden=128,num_experts=2,
            expert_ffn_hidden=64,top_k=1,use_moe=False,use_engram=False,
            head_rank=32,head_tied_input=False)
        model=T64CSHybrid(cfg).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=6e-4,weight_decay=.01)
        nparams=sum(p.numel() for p in model.parameters())
        before_state=next(model.parameters()).detach().clone()
        initial_dev=scalar_eval(torch,model,dev,device)
        probe=train[:2]
        initial_train_probe=scalar_eval(torch,model,probe,device)
        randomizer=random.Random(20261103)
        steps=[]
        for i in range(args.steps):
            batch=randomizer.sample(train,args.batch_size)
            x,y=fixed_batch(torch,batch,device)
            opt.zero_grad(set_to_none=True)
            logits,aux=model(x)
            if logits.shape!=(args.batch_size,SEQ,VOCAB):
                raise ValueError("Wrong native student-head size")
            loss=F.cross_entropy(logits.float().reshape(-1,VOCAB),
                                 y.reshape(-1),ignore_index=-100)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite actual CE loss")
            loss.backward()
            grad_ok=any(p.grad is not None and
                        bool(torch.any(p.grad.abs()>0).item()) for p in model.parameters())
            if not grad_ok:
                raise RuntimeError("CE targets not updating student weights")
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
            ensure_ollama_still_idle(ollama)
            steps.append({"step":i+1,"ce_nats":round(float(loss.detach()),6),
                          "assistant_targets":int((y!=-100).sum()),
                          "eos_targets":int((y==EOS).sum()),
                          "masked_non_assistant":int((y==-100).sum())})
            print("GPU2_CE_STEP",json.dumps(steps[-1],sort_keys=True),flush=True)
        final_dev=scalar_eval(torch,model,dev,device)
        final_train_probe=scalar_eval(torch,model,probe,device)
        params_changed=not torch.equal(before_state,next(model.parameters()).detach())
        if not params_changed:
            raise RuntimeError("No actual model weight change")
        torch.cuda.synchronize()
        receipt={
            "schema":"t64-gpu2-english-mellum-student-ce-canary-v1",
            "mode":"private research integration canary on source-family INNER_DEV",
            "model_class":"T64CSHybrid","geometry":asdict(cfg),
            "pinned_private_local_model_source_shas":local_model_hashes,
            "parameter_count":nparams,"CUDA_GPU_index":2,
            "CUDA_GPU_uuid":admission.GPU_UUID,
            "torch_version":torch.__version__,"cuda_version":torch.version.cuda,
            "preflight":hardware,"source_proof":proof,
            "steps":steps,"optimizer":"AdamW","loss":"assistant-only CE; KD coefficient=0",
            "initial_inner_dev_ce_nats_per_target":initial_dev,
            "final_inner_dev_ce_nats_per_target":final_dev,
            "initial_train_probe_ce_nats_per_target":initial_train_probe,
            "final_train_probe_ce_nats_per_target":final_train_probe,
            "actual_weight_change_verified":params_changed,
            "int4_qat_enabled":False,"moe_enabled":False,"engram_enabled":False,
            "native_student_EOS0_trained":True,
            "native_BOS_EOT_role_thinking_IDs_trained":False,
            "teacher_logits_loaded":False,"teacher_KD_used":False,
            "teacher_model_loaded":False,
            "authoritative_model_quality_established":False,
            "physical_n64_generated_text":False,
            "release_qualified":False,
            "CUDA_peak_allocated_mib":round(torch.cuda.max_memory_allocated()/1048576,2),
            "CUDA_peak_reserved_mib":round(torch.cuda.max_memory_reserved()/1048576,2),
            "original_GPU0_DeepSeek_untouched":True,
            "gpu2_lease_holder":holder,
            "finished_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        args.output_dir.mkdir(parents=True,mode=0o700)
        checkpoint=args.output_dir/"STUDENT_CE_CANARY_PRIVATE.pt"
        torch.save({"model_state":model.state_dict(),"config":asdict(cfg),
                    "student_sha":TOKENIZER_SHA,"steps":args.steps,
                    "source_sha":SOURCE_SHA},checkpoint)
        checked=torch.load(checkpoint,map_location="cpu",weights_only=False)
        if checked["student_sha"]!=TOKENIZER_SHA or len(checked["model_state"])!=len(model.state_dict()):
            raise RuntimeError("Private checkpoint round-trip failed")
        receipt["checkpoint_size_bytes"]=checkpoint.stat().st_size
        receipt["checkpoint_sha256"]=sha(checkpoint)
        succeeded=True
    finally:
        admission.atomic_lease(holder,"free","SCO-396 GPU2 CE canary finished","")
    # The output is deliberately published only after CAS release succeeded.
    if succeeded:
        if not any(line.startswith("2\tfree\t") for line in
                   admission.LEASE.read_text(encoding="utf-8-sig").splitlines()):
            raise RuntimeError("GPU2 lease postrun readback not free")
        receipt["gpu2_lease_released_and_verified"]=True
        target=args.output_dir/"CE_CANARY_RESULT.json"
        with target.open("x",encoding="utf-8") as f:
            json.dump(receipt,f,sort_keys=True,indent=2)
            f.write("\n")
        print("GPU2_CE_CANARY_PASSED",json.dumps({
            "steps":len(steps),"dev_ce_before":initial_dev,
            "dev_ce_after":final_dev,"train_probe_before":initial_train_probe,
            "train_probe_after":final_train_probe,
            "checkpoint_sha256":receipt["checkpoint_sha256"],
            "receipt_sha256":sha(target)},sort_keys=True),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--steps",type=int,default=12)
    p.add_argument("--batch-size",type=int,default=2)
    p.add_argument("--preflight-only",action="store_true")
    run(p.parse_args())

if __name__=="__main__":
    main()

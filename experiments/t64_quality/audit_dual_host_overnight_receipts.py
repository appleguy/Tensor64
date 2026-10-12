#!/usr/bin/env python3
"""Read-only SHA/metric/receipt audit of completed Tensor64 overnight training.

Runs on Mac or native Windows. Does NOT load torch checkpoints or modify
original data/checkpoints. Outputs a create-only private audit report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

def digest(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda:file.read(4*1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def job_info(root:Path, directory:Path, family:str, check_hash:bool=True) -> dict:
    errors=[]
    def bad(msg):
        errors.append(msg)
    windows=family=="windows"
    p=directory
    recfile=p/("receipt.json" if windows else "training_launch_receipt.json")
    entry={"name":p.name,"errors":errors,"family":family,"verified":False}
    if not recfile.is_file() or recfile.is_symlink():
        bad("missing/unsafe receipt");return entry
    try:
        rec=json.loads(recfile.read_text(encoding="utf-8"))
        prog=json.loads((p/"progress.json").read_text(encoding="utf-8"))
        meta=json.loads((p/"run_meta.json").read_text(encoding="utf-8"))
    except (ValueError,OSError,KeyError) as e:
        bad("missing/invalid progress or run meta: "+repr(e));return entry
    status=rec.get("state") if windows else rec.get("status")
    if status!=("COMPLETE" if windows else "FINISHED_EXIT_0"):bad("noncomplete status")
    if rec.get("private_only") is not True:bad("not private")
    if rec.get("exit_code")!=0:bad("nonzero exit code")
    steps=rec.get("steps") if windows else rec.get("job",{}).get("argv",[])
    if not windows:
        try:steps=int(steps[steps.index("--steps")+1])
        except (ValueError,IndexError,TypeError):bad("missing Mac steps");steps=None
    target=rec.get("total_tokens") if windows and "total_tokens" in rec else (
        rec.get("total_training_tokens_target") if windows else
        rec.get("job",{}).get("training_tokens"))
    if prog.get("step")!=steps:bad("step mismatch")
    if prog.get("tokens_seen")!=target:bad("token mismatch")
    if prog.get("qat") is not True:bad("final QAT not active")
    if not isinstance(prog.get("val_nll_fineweb"),(int,float)):bad("no FineWeb metric")
    for name in ("final.pt","latest.pt"):
        expected=rec.get(("final_sha256" if name=="final.pt" else "latest_sha256")
                         if windows else name+"_sha256")
        ck=p/name
        if not ck.is_file() or ck.is_symlink() or not expected:
            bad("missing/unsafe checkpoint or receipt digest: "+name)
        elif check_hash and digest(ck)!=expected:
            bad("checkpoint SHA-256 mismatch: "+name)
    persona=p/"train_persona.bin"
    recorded=((rec.get("source_pins") or rec.get("input_hashes") or {}).get("persona_sha256") if windows else
              rec.get("frozen_persona_sha256"))
    if not persona.is_file() or persona.is_symlink() or not recorded or digest(persona)!=recorded:
        bad("persona digest mismatch")
    arch=rec.get("arch") if windows else rec.get("job",{}).get("arch")
    if arch:
        for key,value in arch.items():
            if meta.get("arch_config",{}).get(key)!=value:
                bad("architecture mismatch: "+key)
    entry.update(steps=prog.get("step"),tokens=prog.get("tokens_seen"),
                 fineweb_nll_exploratory=prog.get("val_nll_fineweb"),
                 tinystories_nll_contaminated=prog.get("val_nll_tinystories"),
                 instruction_nll_contaminated=prog.get("val_nll_instruct"),
                 persona_legacy_score=prog.get("persona_held_out"),
                 training_tokens_per_second=prog.get("tok_s"),
                 expert_drop_fraction=prog.get("expert_drop_frac"),
                 engram_gate_mean=prog.get("engram_gate_mean"),
                 params=meta.get("params_total"),
                 checkpoint_sha256_verified=check_hash and not errors,
                 verified=not errors)
    return entry

def run(roots, family:str, output:Path, *, check_hash=True):
    if output.exists() or output.is_symlink():raise RuntimeError("create-only audit output occupied")
    jobs=[]
    for root in roots:
        if root.is_symlink() or not root.is_dir():raise RuntimeError("unsafe or missing root "+str(root))
        for p in sorted(root.iterdir()):
            if p.is_dir() and not p.is_symlink() and p.name.startswith(("canary_","pilot_","study_","study80k_")):
                j=job_info(root,p,family,check_hash=check_hash)
                j["series"]=root.name
                jobs.append(j)
                print(root.name,p.name,"VERIFIED" if j["verified"] else "FAIL",j["errors"],flush=True)
    data={
        "schema":"t64-private-overnight-two-host-receipt-audit-v1",
        "host_family":family,"private":True,"raw_text_exported":False,
        "checkpoint_weights_exported":False,"checkpoint_hash_recomputed":check_hash,
        "validation_warning":"TinyStories and instruct legacy validation contaminated; FineWeb independent heldout not fully certified",
        "complete_verified":sum(1 for j in jobs if j["verified"]),
        "job_count":len(jobs),"total_verified_training_tokens":sum(
            j.get("tokens",0) for j in jobs if j["verified"] and j["name"].startswith(("study_","study80k_","pilot_"))),
        "jobs":jobs,"release_authorized":False,
    }
    with output.open("x",encoding="utf-8") as file:
        json.dump(data,file,indent=2,sort_keys=True)
        file.write("\n")
    print("AUDIT_TOTAL",data["complete_verified"],"/",data["job_count"],"training tokens",data["total_verified_training_tokens"],flush=True)
    return 0 if data["complete_verified"]==data["job_count"] and data["job_count"] else 2

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--family",required=True,choices=("mac","windows"))
    a.add_argument("--root",type=Path,action="append",required=True)
    a.add_argument("--output",type=Path,required=True)
    a.add_argument("--fast",action="store_true",help="Skip re-hashing checkpoint bytes; metadata-only")
    q=a.parse_args()
    sys.exit(run(q.root,q.family,q.output,check_hash=not q.fast))
if __name__=="__main__":main()

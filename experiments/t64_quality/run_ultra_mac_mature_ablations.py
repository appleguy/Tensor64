#!/usr/bin/env python3
"""Matched 12k-step private Mac MPS dense/Engram/MoE study.

Only after both earlier Mac series have terminal success. All model fits,
data pins and resource checks preserved. Does not interrupt inference.
Runs sequentially, fail closed, immutable target directories.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import subprocess,time
from experiments.t64_quality.ultra_architecture_sweep import (
 DEFAULT_QUEUE,DEFAULT_AUTH,ARMS,REPO,job_specs,run_arm,verify_admission,sha
)
from experiments.t64_quality.prepare_ultra_architecture_followon import ROOT as FOLLOW_ROOT, require_original_series_complete
ROOT=Path("/Volumes/NVM/Tensor64-Private/working/t64q1/sweeps/mature_control_20261012_v1")
ARMS_ORDER=("A2_recur3_shared","E1_engram_shared","M3_moe_top2_routetied")
STEPS=12000
TOKENS=STEPS*32*256

def mature_job(queue,name,root):
    q=next(x for x in job_specs(queue,"study",root) if x["name"]==name)
    q["target_dir"]=str(root/("study12k_"+name))
    q["phase"]="study"
    argv=q["argv"]
    argv[argv.index("--save-dir")+1]=q["target_dir"]
    for flag,val in (
        ("--steps",STEPS),("--warmup",1000),("--val-every",1500),
        ("--val-seqs",64),("--ckpt-every",4000),
        ("--persona-samples",1),("--persona-max-new-tokens",32)
    ):
        argv[argv.index(flag)+1]=str(val)
    q["training_tokens"]=TOKENS
    q["status"]="PREPARED_ONLY"
    q["heldout_caveat"]="legacy TinyStories/instruct contamination; FineWeb source-independence not certified"
    return q

def check_prereqs():
    require_original_series_complete()
    other=FOLLOW_ROOT/"mac_night_20261012_series.jsonl"
    if other.is_symlink() or not other.is_file():raise RuntimeError("follow-on journal missing")
    lines=other.read_text().splitlines()
    if not lines or json.loads(lines[-1]).get("event")!="MAC_FOLLOWON_SERIES_COMPLETE":
        raise RuntimeError("earlier Mac 12k series not finished")
    result=subprocess.check_output(["git","branch","--show-current"],cwd=REPO,text=True).strip()
    if result!="main":raise RuntimeError("not on main")

def run(root=ROOT):
    root.mkdir(parents=True,exist_ok=True)
    journal=root/"matched_mature_events_v1.jsonl"
    if journal.exists() or journal.is_symlink():raise RuntimeError("create-only journal exists")
    check_prereqs()
    queue=json.loads(DEFAULT_QUEUE.read_text())
    with journal.open("x",buffering=1) as jf:
        def event(kind,**kw):
            v=dict(event=kind,epoch=time.time(),**kw)
            jf.write(json.dumps(v,sort_keys=True)+"\n")
            print(v,flush=True)
        event("MATURE_SERIES_START",
              source_queue_sha256=sha(DEFAULT_QUEUE),
              authorization_sha256=sha(DEFAULT_AUTH),
              training_tokens_per_arm=TOKENS,models=ARMS_ORDER)
        try:
            for name in ARMS_ORDER:
                spec=mature_job(queue,name,root)
                dest=Path(spec["target_dir"])
                if dest.exists() or dest.is_symlink():raise RuntimeError("occupied target "+name)
                verify_admission(DEFAULT_QUEUE,DEFAULT_AUTH)
                event("ARM_START",name=name)
                code=run_arm(spec,DEFAULT_QUEUE,root)
                if code:raise RuntimeError("trainer exit "+str(code))
                rec=json.loads((dest/"training_launch_receipt.json").read_text())
                prog=json.loads((dest/"progress.json").read_text())
                if (rec.get("status")!="FINISHED_EXIT_0" or
                    prog.get("step")!=STEPS or prog.get("tokens_seen")!=TOKENS or
                    prog.get("qat") is not True or
                    not (dest/"final.pt").is_file()):
                    raise RuntimeError("mature arm incomplete "+name)
                event("ARM_SUCCESS",name=name,
                      fineweb_nll_exploratory=prog.get("val_nll_fineweb"),
                      training_tokens_per_second=prog.get("tok_s"),
                      expert_drop_fraction=prog.get("expert_drop_frac"),
                      engram_gate_mean=prog.get("engram_gate_mean"),
                      persona_legacy_score=prog.get("persona_held_out"))
            event("MATURE_SERIES_COMPLETE")
        except BaseException as e:
            event("MATURE_SERIES_HALTED",error=repr(e))
            raise

if __name__=="__main__":run()

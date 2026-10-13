#!/usr/bin/env python3
"""Safely queue general assistant-only SFT after the historical mixed-persona run.

No persona data, no synthetic assistant generation, no parallel GPU trainer.
Inputs: immutable G11 pretrained QAT model, existing filtered Smol-SmolTalk,
document-boundary-aware uint16 token / uint8 assistant label masks.
"""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import run_streamed_groups_windows_overnight as B

ROOT=B.R/"runs"/"persona_free_existing_assistant_SFT_20261013_v8"
DATA=B.R/"data_existing_sft_8k_20261013_v1"
V5=B.R/"runs"/"cuda_depth18_engram_moe_20261012_v5"
INIT=B.R/"runs"/"overnight_streamed_group_sections_20261012_v4"/"study80k_G11_2groups3layers2passes_f1792"/"final.pt"
INIT_SHA="972e0eee7fd2e9eac2cf3ddb4a713c622bb542fbfa9b70973400ab0163406322"
GUARD=V5/"canary_A2_12step_dense"/"OWNER_PERSONA_TRAINING_PAUSED.txt"

def safe_to_train():
 if not GUARD.is_file() or GUARD.is_symlink():
  raise RuntimeError("owner no-persona boundary guard missing")
 j=V5/"events.jsonl"
 if not j.is_file():raise RuntimeError("v5 historical job missing")
 lines=j.read_text().splitlines()
 if not lines:return False
 tail=json.loads(lines[-1])
 if tail.get("event")=="SERIES_HALTED":
  if not "canary_A2_12step_dense" in tail.get("reason",""):
   raise RuntimeError("v5 stopped for unexpected reason: "+str(tail))
  return True
 if tail.get("event")=="SERIES_COMPLETE":
  raise RuntimeError("legacy persona-bearing v5 completed unexpectedly; review separately")
 return False
def wait_inputs(emit):
 deadline=time.monotonic()+5*3600
 while True:
  if DATA.exists() and (DATA/"build_manifest.json").is_file() and safe_to_train():
   break
  if time.monotonic()>deadline:raise RuntimeError("corpus/historical GPU admission timed out")
  time.sleep(30)
 if B.sha(INIT)!=INIT_SHA:raise RuntimeError("G11 pretrained final SHA changed")
 j=json.loads((DATA/"build_manifest.json").read_text())
 if j.get("schema")!="t64-private-document-disjoint-corpus-v2":
  raise RuntimeError("new assistant SFT corpus schema invalid")
 if j.get("docs_by_family_split",{}).get("dialogue:train",0)<100000:
  raise RuntimeError("new existing assistant source too small")
 if j.get("token_counts",{}).get("dialogue:train",0)<10000000:
  raise RuntimeError("new source fewer than 10M training tokens")
 if j.get("docs_by_family_split",{}).get("dialogue:val",0)<1000:
  raise RuntimeError("insufficient heldout conversations")
 for name,meta in j.get("files",{}).items():
  if B.sha(DATA/name)!=meta["sha256"]:
   raise RuntimeError("source validation mismatch: "+name)
 emit("ASSISTANT_SFT_SOURCE_SHA_VERIFIED",
      train_docs=j["docs_by_family_split"]["dialogue:train"],
      val_docs=j["docs_by_family_split"]["dialogue:val"],
      train_tokens=j["token_counts"]["dialogue:train"])

def stage(name,steps,batch,accum,emit):
 out=ROOT/name
 if out.exists() or out.is_symlink():
  raise RuntimeError("create-only stage occupied: "+name)
 B.preflight()
 args=[sys.executable,"-u",str(B.REPO/"experiments"/"t64_quality"/"train_existing_assistant_sft_v2.py"),
       "--data-root",str(DATA),
       "--pretrained-checkpoint",str(INIT),"--pretrained-sha256",INIT_SHA,
       "--output",str(out),"--steps",str(steps),
       "--batch-size",str(batch),"--grad-accum",str(accum),
       "--seq-len","128","--lr","0.0001","--seed","1996",
       "--qat-start-frac","0.75"]
 if "--persona" in args or "--mix" in args:
  raise RuntimeError("persona mix or persona source forbidden")
 env=os.environ.copy();env.update(OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",
                                   PYTHONPATH=str(B.REPO),TOKENIZERS_PARALLELISM="false")
 emit("STAGE_START",stage=name,steps=steps,source="existing_smol_smoltalk_only")
 with (ROOT/(name+"_train.log")).open("x") as log:
  result=subprocess.run(args,cwd=B.REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
 if result.returncode:
  raise RuntimeError("assistant-only stage returned error: "+name)
 receipt=json.loads((out/"receipt.json").read_text())
 if (receipt.get("state")!="COMPLETE" or
     receipt.get("steps_target")!=steps or
     receipt.get("persona_training_share")!=0.0 or
     receipt.get("train_persona_bin") is not False or
     B.sha(out/"final.pt")!=receipt.get("final_checkpoint_sha256") or
     not math.isfinite(receipt.get("final_heldout_nll",float("inf")))):
  raise RuntimeError("assistant-only new stage failed verification")
 emit("STAGE_VERIFIED",stage=name,steps=steps,
      final_checkpoint_sha256=receipt["final_checkpoint_sha256"],
      heldout_assistant_nll=receipt["final_heldout_nll"])
def main():
 if sys.platform!="win32":raise RuntimeError("Windows CUDA only")
 if ROOT.exists() or ROOT.is_symlink():
  raise RuntimeError("create-only job root exists")
 if subprocess.check_output(["git","-C",str(B.REPO),"branch","--show-current"],text=True).strip()!="main":
  raise RuntimeError("main only")
 ROOT.mkdir(parents=True,exist_ok=False)
 with (ROOT/"events.jsonl").open("x",buffering=1) as f:
  def emit(event,**kw):f.write(json.dumps({"time":time.time(),"event":event,**kw})+"\n")
  emit("WAIT_EXISTING_ASSISTANT_CORPUS_AND_LEGACY_QUEUE_HALT",
       training_host="WRX80 CUDA",persona_training_share=0.0)
  try:
   wait_inputs(emit)
   stage("canary48",48,8,2,emit)
   stage("study2000",2000,8,4,emit)
   emit("SERIES_COMPLETE",no_persona_examples_or_generation=True)
  except BaseException as e:
   emit("SERIES_HALTED",reason=repr(e))
   raise
if __name__=="__main__":main()

#!/usr/bin/env python3
"""Native Windows CUDA asymmetric-group depth-18 sequential admission.

Strictly AFTER G10/G11 and v5 end, never simultaneous with CUDA training.
All data frozen and rehashed with owner private authorization. Each arm:
48-step QAT canary, then 20k steps 163,840,000 training tokens.
No Mac MPS, no model checkpoint modification, no other agent or inference kill.
"""
from __future__ import annotations
import json
import pathlib
import subprocess
import sys
import time
import run_streamed_groups_windows_overnight as B

PREV=B.R/"runs"/"cuda_depth18_engram_moe_20261012_v5"/"events.jsonl"
OUT=B.R/"runs"/"cuda_asymmetric_depth18_20261012_v6"
BASE=dict(B.BASE, n_groups=2, n_physical_layers=2, shared_ffn_hidden=1792,
          core_resident=False, kv_share_loops=True, use_moe=False,
          use_engram=False)
ARMS=(
 ("C12_2x2x3_control",dict(BASE,loops=3)),
 ("C18_2x2x4plus5",dict(BASE,loops=5,loops_per_group=[4,5])),
 ("C18_2x2x4plus5_reinject",dict(BASE,loops=5,loops_per_group=[4,5],
                                 loop_inject=True)),
)
EXPECTED_V5=(
 "E0_12step_none","EH_12step_hashed_16k","D12_3x2x2",
 "D18_3x2x3","D18_3x2x3_reinject","A2_12step_dense",
 "M3_12step_route_tied_moe",
)
def validate():
 for name,arch in ARMS:
  counts=arch.get("loops_per_group",[arch["loops"]]*arch["n_groups"])
  assert len(counts)==2
  assert arch["n_groups"]==arch["n_physical_layers"]==2
  assert arch["d_model"]==512 and arch["shared_ffn_hidden"]==1792
  assert arch["kv_share_loops"] and not arch["core_resident"]
  assert sum(counts)*arch["n_physical_layers"]==(18 if name.startswith("C18_") else 12)
 assert len({name for name,_ in ARMS})==len(ARMS)

def wait_previous():
 deadline=time.monotonic()+36*3600
 while True:
  if not PREV.is_file() or PREV.is_symlink():
   raise RuntimeError("v5 prerequisite journal missing/redirected")
  lines=PREV.read_text().splitlines()
  event=json.loads(lines[-1]).get("event") if lines else None
  if event=="SERIES_COMPLETE":
   for name in EXPECTED_V5:
    for phase,steps,tokens in (("canary",48,98304),("study",20000,163840000)):
     p=PREV.parent/(phase+"_"+name)
     j=json.loads((p/"receipt.json").read_text())
     if (j.get("state")!="COMPLETE" or j.get("steps")!=steps or
         j.get("tokens")!=tokens or
         B.sha(p/"final.pt")!=j.get("final_sha256") or
         B.sha(p/"latest.pt")!=j.get("latest_sha256")):
      raise RuntimeError("v5 predecessor receipt or checkpoint corrupt: "+str(p))
   return
  if event=="SERIES_HALTED":
   raise RuntimeError("v5 did not finish; asym queue refused")
  if time.monotonic()>deadline:
   raise RuntimeError("v5 prerequisite exceeded 36h; no GPU acquired")
  time.sleep(45)

def main():
 validate()
 if sys.platform!="win32":
  raise RuntimeError("WRX80 Windows CUDA only")
 if OUT.exists() or OUT.is_symlink():
  raise RuntimeError("create-only v6 output root already exists")
 if subprocess.check_output(["git","-C",str(B.REPO),"branch","--show-current"],
                            text=True).strip()!="main":
  raise RuntimeError("main branch only")
 OUT.mkdir(parents=True,exist_ok=False)
 B.OUT=OUT
 with (OUT/"events.jsonl").open("x",buffering=1) as out:
  def emit(event,**fields):
   out.write(json.dumps({"epoch":time.time(),"event":event,**fields})+"\n")
  emit("WAITING_FOR_V5",order=[x for x,_ in ARMS],
       training_host="WRX80 native Windows CUDA",
       immutable="source pins and all prior checkpoints")
  try:
   wait_previous()
   B.preflight()
   pins=B.sources()
   emit("PRIOR_V5_SHA_VERIFIED",pins=pins)
   for name,arch in ARMS:
    for phase in ("canary","study"):
     emit("START",arm=name,phase=phase)
     status=B.stage(name,arch,phase,pins)
     emit("VERIFIED",arm=name,phase=phase,state=status)
   emit("SERIES_COMPLETE")
  except BaseException as e:
   emit("SERIES_HALTED",reason=repr(e))
   raise

if __name__=="__main__":
 main()

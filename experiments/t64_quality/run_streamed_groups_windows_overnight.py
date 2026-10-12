#!/usr/bin/env python
"""Private, Windows-native Tensor64 grouped-streaming overnight sweeps.

Create-only per arm; source hashes pinned to repo queue; no inference service
restart or kill. Fail closed if any CUDA/resource/training check fails.
"""
import hashlib, json, os, pathlib, shutil, subprocess, sys, time
R=pathlib.Path(r"T:\z-scratch\t64q1")
REPO=R/"repo"
DATA=R/"data_nr"
OUT=R/"runs"/"overnight_streamed_20261012_v1"
PERSONA=R/"runs"/"t64cs_ablate_noengram_50k_nr_20261011"/"train_persona.bin"
QUEUE=REPO/"docs"/"research_notes"/"2026-10-11_matched_kv_train_queue_v1.json"
AUTH=REPO/"docs"/"research_notes"/"2026-10-11_owner_private_training_authorization_v1.json"
BASE={"n_heads":8,"n_kv_heads":2,"head_dim":64,"d_model":512,
      "shared_ffn_hidden":1408,"core_resident":False,
      "kv_share_loops":True,"use_moe":False,"use_engram":False}
# Promote useful resident-memory headroom into distinctive layer groups,
# wider feed-forward capacity and a wider representational stream.
ARMS=[
 ("G1_3groups2layers2passes_f1408",dict(n_groups=3,n_physical_layers=2,loops=2)),
 ("G2_3groups2layers2passes_f1792",dict(n_groups=3,n_physical_layers=2,loops=2,shared_ffn_hidden=1792)),
 ("G3_2groups2layers3passes_f2304",dict(n_groups=2,n_physical_layers=2,loops=3,shared_ffn_hidden=2304)),
 ("G4_3groups2layers2passes_d640_f1536",dict(n_groups=3,n_physical_layers=2,loops=2,d_model=640,n_heads=10,shared_ffn_hidden=1536)),
 ("G5_2groups2layers2passes_f2304",dict(n_groups=2,n_physical_layers=2,loops=2,shared_ffn_hidden=2304)),
 ("G6_3groups2layers2passes_f2304",dict(n_groups=3,n_physical_layers=2,loops=2,shared_ffn_hidden=2304)),
]
MIX="fineweb=0.45,tinystories=0.20,instruct=0.33,persona=0.02"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
 return h.hexdigest()
def gpu():
 r=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free,utilization.gpu",
  "--format=csv,noheader,nounits"],text=True,timeout=25).strip().splitlines()[0]
 return [int(float(x)) for x in r.split(",")]
def preflight():
 if sys.platform!="win32":raise RuntimeError("Native Windows only")
 if subprocess.check_output(["git","-C",str(REPO),"branch","--show-current"],text=True).strip()!="main":
  raise RuntimeError("main branch required")
 if shutil.disk_usage(R).free<10*(1024**3):raise RuntimeError("T drive less than 10GiB free")
 import torch
 if not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
 free,util=gpu()
 if free<11500 or util>=60:raise RuntimeError(f"GPU potentially serving inference: free {free}MiB, utilization {util}%")
 # Check active Tensor64 training without matching this script's own command line.
 ps=subprocess.check_output(["powershell.exe","-NoProfile","-Command",
  "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'train_t64cs.py' } | Select-Object -ExpandProperty ProcessId"],
  text=True,timeout=30)
 if ps.strip():raise RuntimeError("another Tensor64 training process is already active")
def sources():
 q=json.loads(QUEUE.read_text())
 auth=json.loads(AUTH.read_text())
 if auth.get("owner_research_use_authorized")!=True or auth.get("release_policy",{}).get("publication_or_distribution_authorized")!=False:
  raise RuntimeError("owner-private-use authorization missing")
 out={"queue_sha256":sha(QUEUE),"authorization_sha256":sha(AUTH)}
 for name,p in q["source_data_pins"].items():
  if not name.endswith(".bin"):continue
  file=DATA/name
  if not file.is_file() or file.is_symlink() or file.stat().st_size!=p["bytes"] or sha(file)!=p["sha256"]:
   raise RuntimeError(f"source pin mismatch: {name}")
  out[name]=p["sha256"]
 if not PERSONA.is_file() or PERSONA.is_symlink():raise RuntimeError("frozen Windows persona missing")
 out["persona_sha256"]=sha(PERSONA)
 tokenizer=DATA/"tokenizer"/"tokenizer.json"
 if not tokenizer.is_file():raise RuntimeError("tokenizer missing")
 out["tokenizer_sha256"]=sha(tokenizer)
 return out
def done(p,stage,steps,tokens):
 r=p/"receipt.json"
 if not r.is_file():return False
 j=json.loads(r.read_text())
 if j.get("state")!="COMPLETE" or j.get("steps")!=steps or j.get("tokens")!=tokens:return False
 return (p/"final.pt").is_file() and sha(p/"final.pt")==j.get("final_sha256")
def stage(name,cfg,kind,basepins):
 steps=48 if kind=="canary" else 20000
 batch=8 if kind=="canary" or cfg["d_model"]==640 else 16
 accum=1 if kind=="canary" else (4 if batch==8 else 2)
 total=steps*batch*accum*256
 dst=OUT/(kind+"_"+name)
 if dst.exists() or dst.is_symlink():
  if done(dst,kind,steps,total):return "SKIPPED_VALID"
  raise RuntimeError("create-only dir occupied or partial: "+str(dst))
 preflight()
 dst.mkdir(parents=True,exist_ok=False)
 shutil.copyfile(PERSONA,dst/"train_persona.bin")
 if sha(dst/"train_persona.bin")!=basepins["persona_sha256"]:raise RuntimeError("persona copy mismatch")
 argv=[sys.executable,"-u",str(REPO/"experiments"/"t64_quality"/"train_t64cs.py"),
  "--data-dir",str(DATA),"--save-dir",str(dst),"--device","cuda","--arch",json.dumps(cfg,sort_keys=True),
  "--steps",str(steps),"--batch-size",str(batch),"--grad-accum",str(accum),"--seq-len","256",
  "--lr","0.0006","--min-lr-frac","0.1","--weight-decay","0.1","--seed","1996",
  "--mix",MIX,"--warmup",str(min(1000,max(10,steps//10))),
  "--qat-start-frac","0.75","--log-every",str(8 if kind=="canary" else 250),
  "--val-every",str(48 if kind=="canary" else 2000),"--val-seqs",str(8 if kind=="canary" else 64),
  "--ckpt-every",str(steps),"--persona-samples","1",
  "--persona-max-new-tokens",str(16 if kind=="canary" else 32),
  "--no-resume"]
 receipt={"state":"RUNNING","name":name,"phase":kind,"arch":cfg,
  "source_pins":basepins,"start_epoch":time.time(),"argv":argv,
  "total_training_tokens_target":total,"private_only":True,"release_allowed":False}
 (dst/"receipt.json").write_text(json.dumps(receipt,indent=2))
 env=os.environ.copy();env["OMP_NUM_THREADS"]="6";env["MKL_NUM_THREADS"]="6"
 env["PYTHONPATH"]=str(REPO)
 log=dst/"train.log"
 print("START",name,kind,"tokens",total,"GPU",gpu(),flush=True)
 with log.open("x") as f:
  p=subprocess.run(argv,cwd=REPO,stdout=f,stderr=subprocess.STDOUT,env=env)
 receipt["end_epoch"]=time.time();receipt["exit_code"]=p.returncode
 if p.returncode==0 and (dst/"final.pt").is_file() and (dst/"progress.json").is_file():
  progress=json.loads((dst/"progress.json").read_text())
  if progress.get("step")==steps and progress.get("tokens_seen")==total and progress.get("qat") is True:
   receipt["state"]="COMPLETE";receipt["steps"]=steps;receipt["tokens"]=total
   receipt["final_sha256"]=sha(dst/"final.pt");receipt["latest_sha256"]=sha(dst/"latest.pt")
   receipt["progress"]=progress
  else:receipt["state"]="FAIL_METRICS"
 else:receipt["state"]="FAIL_TRAIN"
 (dst/"receipt.json").write_text(json.dumps(receipt,indent=2))
 print("END",name,kind,receipt["state"],"GPU",gpu(),flush=True)
 if receipt["state"]!="COMPLETE":raise RuntimeError(f"arm failed: {name}, {kind}")
 return "COMPLETE"
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 ledger=OUT/"series_events.jsonl"
 if ledger.exists() or ledger.is_symlink():raise RuntimeError("Series ledger exists: do not double launch")
 preflight(); pins=sources()
 with ledger.open("x",buffering=1) as lf:
  def event(**kwargs):
   lf.write(json.dumps({"epoch":time.time(),**kwargs})+"\n")
  event(event="SERIES_START",commit=subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip(),source_pins=pins)
  try:
   for name,override in ARMS:
    cfg=dict(BASE,**override)
    # Every arm must pass a short QAT smoke before its long training study.
    for part in ("canary","study"):
     event(event="LAUNCH",arm=name,phase=part)
     state=stage(name,cfg,part,pins)
     event(event="VERIFIED",arm=name,phase=part,state=state)
   event(event="SERIES_COMPLETE")
  except BaseException as e:
   event(event="SERIES_HALTED",reason=repr(e))
   raise
if __name__=="__main__":
 main()

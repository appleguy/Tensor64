#!/usr/bin/env python
"""Equal-budget Windows section-size control: 3x2x2 vs 2x3x2.

Waits for first safeguarded 6-arm series to succeed before using GPU.
If first series errors or any training/receipt fails, stop without touching
existing checkpoints or inference processes.
"""
import json, os, pathlib, shutil, subprocess, sys, time
import run_streamed_groups_windows_overnight as baseline

B=baseline
OUT=B.R/"runs"/"overnight_streamed_group_sections_20261012_v4"
PREV=B.R/"runs"/"overnight_streamed_long_20261012_v3"/"events.jsonl"
# Identical 6 unique physical layers, 12 virtual layers, width/FFN and budget.
# Only streaming section size and partition count differ.
ORDER=("G10_3groups2layers2passes_f1792",
       "G11_2groups3layers2passes_f1792")
ARM_CONFIG={name:dict(B.BASE,**cfg) for name,cfg in B.ARMS}
ARM_CONFIG.update({
 "G10_3groups2layers2passes_f1792": dict(B.BASE,n_groups=3,n_physical_layers=2,loops=2,shared_ffn_hidden=1792),
 "G11_2groups3layers2passes_f1792": dict(B.BASE,n_groups=2,n_physical_layers=3,loops=2,shared_ffn_hidden=1792),
})
STEPS=80000
BATCH=16
ACCUM=2
TOKEN_TARGET=STEPS*BATCH*ACCUM*256

def wait_first():
 deadline=time.monotonic()+16*3600
 while True:
  if not PREV.is_file() or PREV.is_symlink():raise RuntimeError("primary training journal absent")
  lines=PREV.read_text().splitlines()
  ev=json.loads(lines[-1]).get("event") if lines else None
  if ev=="LONG_SERIES_COMPLETE":return
  if ev=="LONG_SERIES_HALTED":raise RuntimeError("preceding G8/G9 Windows series failed")
  if time.monotonic()>deadline:raise RuntimeError("primary series exceeded wait deadline")
  time.sleep(20)

def train_long(name,pins):
 if name not in ARM_CONFIG:raise ValueError(name)
 dst=OUT/("study80k_"+name)
 if dst.exists() or dst.is_symlink():raise RuntimeError("create-only study directory already occupied")
 B.preflight()
 refreshed=B.sources()
 if refreshed!=pins:raise RuntimeError("source bytes changed since queue admission")
 dst.mkdir(parents=True,exist_ok=False)
 shutil.copyfile(B.PERSONA,dst/"train_persona.bin")
 if B.sha(dst/"train_persona.bin")!=pins["persona_sha256"]:
  raise RuntimeError("source persona copy changed")
 arch=ARM_CONFIG[name]
 args=[sys.executable,"-u",str(B.REPO/"experiments"/"t64_quality"/"train_t64cs.py"),
   "--data-dir",str(B.DATA),"--save-dir",str(dst),"--device","cuda",
   "--arch",json.dumps(arch,sort_keys=True),
   "--steps",str(STEPS),"--batch-size",str(BATCH),"--grad-accum",str(ACCUM),
   "--seq-len","256","--lr","0.0006","--min-lr-frac","0.1",
   "--weight-decay","0.1","--seed","1996","--mix",B.MIX,
   "--warmup","2000","--qat-start-frac","0.75",
   "--log-every","500","--val-every","5000","--val-seqs","128",
   "--ckpt-every","20000","--persona-samples","1",
   "--persona-max-new-tokens","16","--no-resume"]
 receipt=dict(state="RUNNING", arm=name, arch=arch, private_only=True,
              model_release_authorized=False, input_hashes=pins,
              total_tokens=TOKEN_TARGET, steps=STEPS, argv=args,
              start_epoch=time.time(),
              caveat="legacy validation contaminated; no clean gold winner")
 rec=dst/"receipt.json"
 rec.write_text(json.dumps(receipt,indent=2))
 env=os.environ.copy();env["OMP_NUM_THREADS"]="6";env["MKL_NUM_THREADS"]="6";env["PYTHONPATH"]=str(B.REPO)
 print("LONG_START",name,"tokens",TOKEN_TARGET,"gpu",B.gpu(),flush=True)
 with (dst/"train.log").open("x") as log:
  result=subprocess.run(args,cwd=B.REPO,stdout=log,stderr=subprocess.STDOUT,env=env)
 receipt.update(end_epoch=time.time(),exit_code=result.returncode)
 if result.returncode==0 and (dst/"progress.json").is_file():
  pr=json.loads((dst/"progress.json").read_text())
  if (pr.get("step")==STEPS and pr.get("tokens_seen")==TOKEN_TARGET
      and pr.get("qat") is True and (dst/"final.pt").is_file()):
   receipt.update(state="COMPLETE",final_sha256=B.sha(dst/"final.pt"),
                  latest_sha256=B.sha(dst/"latest.pt"),progress=pr)
  else:receipt["state"]="FAIL_METRICS"
 else:receipt["state"]="FAIL_TRAIN"
 rec.write_text(json.dumps(receipt,indent=2))
 print("LONG_DONE",name,receipt["state"],flush=True)
 if receipt["state"]!="COMPLETE":raise RuntimeError("long training failed: "+name)

def main():
 if OUT.exists() or OUT.is_symlink():raise RuntimeError("long run root exists; refuse duplicate")
 OUT.mkdir(parents=True,exist_ok=False)
 j=OUT/"events.jsonl"
 with j.open("x",buffering=1) as f:
  def emit(event,**fields):
   f.write(json.dumps(dict(epoch=time.time(),event=event,**fields))+"\n")
  emit("WAITING_FOR_PRIOR_LONG_SERIES")
  try:
   wait_first()
   B.preflight()
   pins=B.sources()
   emit("PRIOR_G8G9_SERIES_COMPLETE",pins=pins)
   for name in ORDER:
    emit("START",arm=name)
    train_long(name,pins)
    emit("COMPLETE",arm=name)
   emit("LONG_SERIES_COMPLETE")
  except BaseException as e:
   emit("LONG_SERIES_HALTED",error=repr(e));raise

if __name__=="__main__":main()

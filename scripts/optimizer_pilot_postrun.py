#!/usr/bin/env python3
"""Summarize an optimizer arm; rescore/summary artifacts stay outside its save-dir."""
import argparse,json,math,subprocess,sys
from pathlib import Path
ROOT=Path(r"T:\z-scratch\t64q1\optimizer_pilot_20261020\launcher")
def main():
 ap=argparse.ArgumentParser();ap.add_argument("run_dir",type=Path);ap.add_argument("--output",type=Path);ap.add_argument("--val-json",type=Path);ap.add_argument("--run-val-rescore",action="store_true");ap.add_argument("--rescore-script",type=Path,default=Path(__file__).resolve().parents[1]/"experiments/t64_quality/val_rescore_v1.py");ap.add_argument("--dry-run",action="store_true");a=ap.parse_args();r=a.run_dir
 val_path=a.val_json or (ROOT/(r.name+".val_rescore_v1.json"))
 cmd=[sys.executable,str(a.rescore_script),"--run-dir",str(r),"--val-seed","1996","--val-seqs","1024","--batch-size","16","--out",str(val_path)]
 if a.run_val_rescore and not val_path.exists():
  if a.dry_run: print("RESCORE DRY RUN:",json.dumps(cmd))
  else: subprocess.run(cmd,check=True)
 rows=[json.loads(x) for x in (r/"progress.jsonl").read_text().splitlines() if x.strip()]
 rows=[x for x in rows if isinstance(x,dict)]
 vals=json.loads(val_path.read_text()) if val_path.exists() else None
 if isinstance(vals,dict) and "results" in vals: vals=vals["results"]
 if isinstance(vals,list): vals=vals[0] if vals else None
 speed=[x.get("tok_s") for x in rows if 100<=x.get("step",-1)<=350 and isinstance(x.get("tok_s"),(int,float))]
 losses=[x.get("loss") for x in rows if isinstance(x.get("loss"),(int,float))]; norms=[x.get("grad_norm") for x in rows]
 nums=losses+[x for x in norms if isinstance(x,(int,float))];bad=sum(not math.isfinite(float(x)) for x in nums)
 mem=[x.get(k) for x in rows for k in ("peak_gb","gpu_peak_gb","max_memory_gb") if isinstance(x.get(k),(int,float))]
 summary={"run_dir":str(r),"final_train_loss":losses[-1] if losses else None,"val_rescore_v1":vals,"median_tok_s_steps_100_350":sorted(speed)[len(speed)//2] if speed else None,"peak_gb":max(mem) if mem else None,"nonfinite_count":bad,"grad_norm_series":[{"step":x.get("step"),"grad_norm":x.get("grad_norm")} for x in rows if "grad_norm" in x]}
 out=a.output or ROOT/(r.name+".summary.json");out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(summary,indent=2)+"\n");print(json.dumps({"output":str(out),**summary},indent=2))
if __name__=="__main__":main()

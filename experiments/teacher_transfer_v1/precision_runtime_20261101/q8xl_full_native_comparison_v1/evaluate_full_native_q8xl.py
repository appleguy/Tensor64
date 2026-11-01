"""C1 real post-trained LFM Q8XL vs Q8_0 vs BF16 full-native probability fidelity.
Only reads sealed source teacher scores; neither inference nor student training.
"""
from pathlib import Path
import ctypes, hashlib, json, math, os, struct, statistics
from collections import defaultdict
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np

ROOT=Path(r"F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101")
DATA=ROOT/"C1-native-score-inputs"
Q8=Path(r"E:\Tensor64\sco301\gpu1_lfm_posttrained_c1_q8_run_20261101_04")
XL=Path(r"E:\Tensor64\sco301\gpu1_lfm_posttrained_c1_q8xl_run_20261101_05")
BF=ROOT/"BF16-GPU2-20261101-04"/"SCORING_OUTPUT"
FULL={
 "Q8_0":Q8/"T64LP001_LFM_POST_Q4_C1_FULL_660_F32LE.bin",
 "Q8_K_XL":XL/"T64LP001_LFM_POST_Q8XL_C1_FULL_660_F32LE.bin",
 "BF16":BF/"BF16_FULL_NATIVE_128K_LOGP.bin",
}
NLL={
 "Q8_0":Q8/"GOLD_NLL_NATIVE_LFM_POST_Q4_660.jsonl",
 "Q8_K_XL":XL/"GOLD_NLL_NATIVE_LFM_POST_Q8XL_660.jsonl",
 "BF16":BF/"BF16_NATIVE_GOLD_NLL.jsonl",
}
WIDTH=128000;ROWS=660;THRESH=0.05
OUT=XL/"Q8XL_Q8_BF16_NATIVE_FIDELITY_AGGREGATE_20261101.json"
DETAILS=XL/"Q8XL_Q8_BF16_NATIVE_FIDELITY_PRIVATE_DETAILS_20261101.jsonl"

def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for block in iter(lambda:f.read(16*1024*1024),b""):h.update(block)
 return h.hexdigest()

def readp(p):
 with p.open("rb") as f:hdr=f.read(20)
 if len(hdr)!=20 or hdr[:8]!=b"T64LP001" or struct.unpack_from("<IQ",hdr,8)!=(WIDTH,ROWS):
  raise ValueError(f"invalid full-native T64LP001 header: {p}")
 if p.stat().st_size!=20+4*WIDTH*ROWS:raise ValueError("truncated full-native logit vector: "+str(p))
 return np.memmap(p,mode="r",offset=20,shape=(ROWS,WIDTH),dtype="<f4")

def score_rows(path):
 rows=[json.loads(line) for line in path.read_text().splitlines() if line]
 if len(rows)!=ROWS:raise ValueError("gold-NLL count mismatch")
 return rows

def metadata():
 contexts=[json.loads(x) for x in (DATA/"row_index.jsonl").read_text().splitlines() if x]
 if len(contexts)!=26:raise ValueError("C1 26 native contexts missing")
 out=[]
 for c in contexts:
  for row in c["row_receipts"]:
   out.append((c["sample_id"],row["student_position"],row["source_native_gold_id"],
               c["source_family"],row["loss_family"]=="first_byte"))
 if len(out)!=ROWS:raise ValueError("expected exactly 660 C1 source rows")
 return out

def main():
 ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
 if OUT.exists() or DETAILS.exists():raise FileExistsError("do not overwrite aggregate/private originals")
 seq=json.loads((XL/"SEQUENCE_EXIT.json").read_text())
 if seq["jobs"][0]["exitCode"]!=0 or not seq.get("leaseReleased") or seq.get("leaseReleaseError"):
  raise ValueError("Unsloth source/native GPU1 run was not successful and released")
 if seq["holder"]!="SCO-301-LFMPOST-UNSLOTH-Q8XL-C1-GPU1-20261101-V11-01":
  raise ValueError("wrong source/model experiment")
 q8run=json.loads((Q8/"SEQUENCE_EXIT.json").read_text())
 if q8run["jobs"][0]["exitCode"]!=0 or not q8run.get("leaseReleased"):
  raise ValueError("original official Q8 baseline did not complete")
 bfrun=json.loads((BF/"SCORER_RESULT.json").read_text())
 if bfrun.get("full_logits_rows")!=ROWS or not bfrun.get("real_posttrained_BF16_logits"):
  raise ValueError("BF16 reference is not real posttrained native logits")
 if sha(DATA/"lfm-post-byte-events.u16")!="9299eb4591e64545f21782173b23d683d5ca1145121565a65de57f47c102acdd":
  raise ValueError("byte/EOT event map changed")
 events=np.fromfile(DATA/"lfm-post-byte-events.u16",dtype="<u2")
 if events.size!=WIDTH or events.max()!=257 or events[124900]!=256:
  raise ValueError("native byte/EOT/unknown mapping mismatch")
 mats={name:readp(path) for name,path in FULL.items()}
 row_scores={name:score_rows(path) for name,path in NLL.items()}
 positions=metadata()
 measures=defaultdict(list)
 by_family=defaultdict(lambda:defaultdict(list))
 eligible={name:0 for name in FULL}
 max_mass_error={name:0.0 for name in FULL}
 max_gold_error={name:0.0 for name in FULL}
 details=[]
 for i,(ctx,pos,gold,fam,ordinary) in enumerate(positions):
  vec={}; prob={}; byte={}; good={}
  for name in ("Q8_0","Q8_K_XL","BF16"):
   x=np.asarray(mats[name][i],dtype=np.float64)
   if not np.isfinite(x).all() or x.max()>0.001:raise ValueError(f"non-finite/unnormalized logits {name} {i}")
   p=np.exp(x); mass=float(p.sum())
   max_mass_error[name]=max(max_mass_error[name],abs(mass-1))
   if abs(mass-1)>5e-5:raise ValueError(f"probability mass mismatch {name} {i}: {mass}")
   rec=row_scores[name][i]
   if rec["window_id"]!=ctx or rec["token_index"]!=pos or rec["gold_teacher_id"]!=gold:
    raise ValueError(f"context/gold mismatch {name} {i}")
   err=abs(float(rec["gold_nll_nats"])+float(x[gold]))
   max_gold_error[name]=max(max_gold_error[name],err)
   if err>1e-4:raise ValueError(f"gold NLL disagreement {name} {i}")
   b=np.bincount(events,weights=p,minlength=258)/mass
   if abs(float(b.sum())-1)>1e-10:raise ValueError("byte mass not conserved")
   vec[name]=x;prob[name]=p/mass;byte[name]=b
   good[name]=bool(ordinary and b[256]+b[257]<=THRESH)
   eligible[name]+=good[name]
  k8=float(np.dot(prob["BF16"],vec["BF16"]-vec["Q8_0"]))
  kxl=float(np.dot(prob["BF16"],vec["BF16"]-vec["Q8_K_XL"]))
  if min(k8,kxl)<-3e-5:raise ValueError(f"large negative native KL {i}: {k8},{kxl}")
  l8=float(np.abs(byte["BF16"]-byte["Q8_0"]).sum())
  lxl=float(np.abs(byte["BF16"]-byte["Q8_K_XL"]).sum())
  nll8=float(row_scores["Q8_0"][i]["gold_nll_nats"])
  nllxl=float(row_scores["Q8_K_XL"][i]["gold_nll_nats"])
  nllbf=float(row_scores["BF16"][i]["gold_nll_nats"])
  vals={"KL_BF16_to_Q8_0":k8,"KL_BF16_to_Q8_K_XL":kxl,
        "BYTE_L1_BF16_to_Q8_0":l8,"BYTE_L1_BF16_to_Q8_K_XL":lxl,
        "gold_NLL_abs_delta_Q8_0":abs(nll8-nllbf),
        "gold_NLL_abs_delta_Q8_K_XL":abs(nllxl-nllbf)}
  for name,value in vals.items():
   measures[name].append(value)
   by_family[fam][name].append(value)
  details.append({"row":i,"source_family":fam,"student_global_position":pos,
                  "ordinary_first_byte":ordinary,**vals,
                  "eligible_Q8_0":good["Q8_0"],"eligible_Q8_K_XL":good["Q8_K_XL"],
                  "eligible_BF16":good["BF16"]})
 # Existing independent full-Q8 report mean should match to within machine precision.
 official_q8_mean=0.013969741
 q8_mean=statistics.mean(measures["KL_BF16_to_Q8_0"])
 if abs(q8_mean-official_q8_mean)>0.0002:
  raise ValueError(f"baseline Q8 rerun/canonical source mismatch {q8_mean}")
 result={"schema":"t64-real-posttrained-C1-Q8XL-vs-Q8-vs-BF16-full-logprob-v1",
   "scope":"teacher predictions ONLY; no student training/source-disjointness certification",
   "source_models":{"BF16":"LiquidAI/LFM2.5-8B-A1B official posttrained BF16",
                    "Q8_0":"LiquidAI published posttrained Q8_0 SHA256 33ab3b8ce6a964fb8ebac89360c9b3cf72c4fa418d5e4c0a94d46883124d5c02",
                    "Q8_K_XL":"Unsloth posttrained Q8_K_XL SHA256 3e3df81ea436475a727905f01968069f0d2b4bc361b831f10d9137b004c3c395"},
   "contexts":26,"positions":ROWS,"full_vocab_classes":WIDTH,
   "ordinary_positions":sum(p[4] for p in positions),
   "qualified_5pct_byte_targets":eligible,
   "aggregate":{name:{"mean":statistics.mean(vals),"median":statistics.median(vals),"maximum":max(vals),"minimum":min(vals)}
                for name,vals in measures.items()},
   "family_mean":{fam:{name:statistics.mean(vals) for name,vals in d.items()} for fam,d in by_family.items()},
   "max_full_mass_error":max_mass_error,"max_gold_NLL_error":max_gold_error,
   "Q8_K_XL_fraction_positions_lower_KL_than_Q8_0":
       sum(a<b for a,b in zip(measures["KL_BF16_to_Q8_K_XL"],measures["KL_BF16_to_Q8_0"]))/ROWS,
   "source_full_native_logprob_SHA256":{name:sha(path) for name,path in FULL.items()},
   "source_gold_NLL_SHA256":{name:sha(path) for name,path in NLL.items()},
   "native_C1_request_sha256":"ce23cce2cb3ac015b9d435ccbad08d876af008466ca169880dad07e32b20dcd9",
   "Q8XL_supervisor_exit_sha256":sha(XL/"SEQUENCE_EXIT.json"),
   "Q8XL_native_device_peak_MiB":seq["jobs"][0]["vram"]["peakMiB"],
   "gpu1_canonical_lease_released":True,
   "DeepSeek_GPU0_preserved":True,
   "model_quantization_below_Q8":False,
   "synthetic_teacher_used":False}
 with DETAILS.open("x",encoding="utf8") as f:
  for row in details:f.write(json.dumps(row,sort_keys=True)+"\n")
 with OUT.open("x",encoding="utf8") as f:json.dump(result,f,sort_keys=True,indent=2);f.write("\n")
 if json.loads(OUT.read_text())!=result:raise IOError("aggregate readback changed")
 print("Q8XL_C1_FIDELITY_COMPLETE",json.dumps({
    "KL_BF16_Q8_0":result["aggregate"]["KL_BF16_to_Q8_0"]["mean"],
    "KL_BF16_Q8_K_XL":result["aggregate"]["KL_BF16_to_Q8_K_XL"]["mean"],
    "byte_L1_Q8_0":result["aggregate"]["BYTE_L1_BF16_to_Q8_0"]["mean"],
    "byte_L1_Q8_K_XL":result["aggregate"]["BYTE_L1_BF16_to_Q8_K_XL"]["mean"],
    "eligible":eligible,"receipt_sha256":sha(OUT),"source_only":True
 },sort_keys=True),flush=True)
if __name__=="__main__":main()

"""Read-back verified native LFM Q4/Q8/BF16 matched 660-row full-logit study.

No teacher model loaded. Compute real BF16 reference KL to Q4 and Q8, and
their 258-event byte-target deviations. Exact role/source IDs and probability
mass checked on every full 128K native row. Not student-training authorization.
"""
from pathlib import Path
import json,hashlib,struct,math
from collections import defaultdict,Counter
import numpy as np

ROOT=Path(r"F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101")
DATA=ROOT/"C1-native-score-inputs"
Q4=Path(r"E:\Tensor64\sco301\gpu1_lfm_posttrained_c1_run_20261101_02")
Q8=Path(r"E:\Tensor64\sco301\gpu1_lfm_posttrained_c1_q8_run_20261101_04")
BF=ROOT/"BF16-GPU2-20261101-04/SCORING_OUTPUT"
OUT=ROOT/"FULL_PRECISION_LADDER_Q4_Q8_BF16_001"
WIDTH=128000;ROWS=660;THRESH=0.05

def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(16*1024*1024),b""):h.update(b)
 return h.hexdigest()
def get_logits(p):
 with p.open("rb") as f:hdr=f.read(20)
 if hdr[:8]!=b"T64LP001" or struct.unpack_from("<IQ",hdr,8)!=(WIDTH,ROWS) or p.stat().st_size!=20+4*WIDTH*ROWS:
  raise ValueError("full-vocabulary source output geometry invalid")
 return np.memmap(p,mode="r",dtype="<f4",shape=(ROWS,WIDTH),offset=20)
def get_nll(p):
 rec=[json.loads(x) for x in p.read_text().splitlines() if x.strip()]
 if len(rec)!=ROWS:raise ValueError("source gold NLL count changed")
 return rec
def get_meta():
 r=[json.loads(x) for x in (DATA/"row_index.jsonl").read_text().splitlines() if x]
 if len(r)!=26:raise ValueError("C1 26 approved source contexts missing")
 out=[]
 for x in r:
  for y in x["row_receipts"]:
   out.append((x["sample_id"],y["student_position"],y["source_native_gold_id"],
               x["source_family"],y["loss_family"]=="first_byte"))
 if len(out)!=ROWS:raise ValueError("source record count changed")
 return out

def main():
 if OUT.exists():raise FileExistsError("no overwrite of full-precision metrics")
 base=[Q4/"T64LP001_LFM_POST_Q4_C1_FULL_660_F32LE.bin",
       Q8/"T64LP001_LFM_POST_Q4_C1_FULL_660_F32LE.bin",
       BF/"BF16_FULL_NATIVE_128K_LOGP.bin"]
 if sha(DATA/"lfm-post-byte-events.u16")!="9299eb4591e64545f21782173b23d683d5ca1145121565a65de57f47c102acdd":
  raise ValueError("source 258-event map changed")
 for directory,expected in ((Q4,5425),(Q8,9099)):
  se=json.loads((directory/"SEQUENCE_EXIT.json").read_text())
  if se["jobs"][0]["exitCode"]!=0 or se["jobs"][0]["vram"]["peakMiB"]!=expected or not se.get("leaseReleased"):
   raise ValueError("GPU1 native source scorer did not complete/release")
 bref=json.loads((BF/"SCORER_RESULT.json").read_text())
 if bref["full_logits_rows"]!=660 or not bref["real_posttrained_BF16_logits"]:
  raise ValueError("BF16 source not complete")
 lps=[get_logits(f) for f in base]
 scores=[
  get_nll(Q4/"GOLD_NLL_NATIVE_LFM_POST_Q4_660.jsonl"),
  get_nll(Q8/"GOLD_NLL_NATIVE_LFM_POST_Q4_660.jsonl"),
  get_nll(BF/"BF16_NATIVE_GOLD_NLL.jsonl")
 ]
 event=np.fromfile(DATA/"lfm-post-byte-events.u16",dtype="<u2")
 if len(event)!=WIDTH or event[124900]!=256:raise ValueError("native event grouping invalid")
 positions=get_meta()
 byfam=defaultdict(lambda:defaultdict(list))
 details=[]
 stats={n:{"eligible":0,"ordinary":0,"terminal":0,"max_full_mass_error":0.0,"max_nll_error":0.0} for n in ("Q4","Q8","BF16")}
 for i,(name,st,gold,family,ordinary) in enumerate(positions):
  native=[]; events=[]
  for j,label in enumerate(("Q4","Q8","BF16")):
   x=np.asarray(lps[j][i],dtype=np.float64)
   if not np.isfinite(x).all() or x.max()>1e-3:raise ValueError("invalid native full log-prob vector")
   p=np.exp(x)
   mass=float(p.sum())
   stats[label]["max_full_mass_error"]=max(stats[label]["max_full_mass_error"],abs(mass-1))
   if abs(mass-1)>5e-5:raise ValueError("nonconserved teacher probability mass")
   rec=scores[j][i]
   if rec["window_id"]!=name or rec["token_index"]!=st or rec["gold_teacher_id"]!=gold:
    raise ValueError("different teacher role or gold token indexing")
   err=abs(float(rec["gold_nll_nats"])+float(x[gold]))
   stats[label]["max_nll_error"]=max(stats[label]["max_nll_error"],err)
   if err>1e-4:raise ValueError("source gold NLL doesn't match full native vector")
   q=np.bincount(event,weights=p,minlength=258).astype(np.float64)/mass
   if abs(float(q.sum())-1)>1e-10:raise ValueError("byte event probability mass changed")
   target=bool(ordinary and q[256]+q[257]<=THRESH)
   stats[label]["ordinary"]+=ordinary
   stats[label]["terminal"]+=not ordinary
   stats[label]["eligible"]+=target
   native.append((x,p,target))
   events.append(q)
  x4,p4,m4=native[0];x6,p6,m6=native[1];xbf,pbf,mb=native[2]
  kl4=float(np.dot(pbf,xbf-x4))
  kl6=float(np.dot(pbf,xbf-x6))
  kl6to4=float(np.dot(p6,x6-x4))
  if min(kl4,kl6,kl6to4)<-3e-5:raise ValueError("native KL negative beyond numerical roundoff")
  l1_4=float(np.abs(events[0]-events[2]).sum())
  l1_6=float(np.abs(events[1]-events[2]).sum())
  d={"index":i,"source_family":family,"student_global_pos":st,
      "is_ordinary":ordinary,"KL_BF16_to_Q4":kl4,"KL_BF16_to_Q8":kl6,
      "KL_Q8_to_Q4":kl6to4,"BYTE_L1_BF16_vs_Q4":l1_4,
      "BYTE_L1_BF16_vs_Q8":l1_6,"Q4_eligible":m4,"Q8_eligible":m6,
      "BF16_eligible":mb,
      "GOLD_NLL_Q4":float(scores[0][i]["gold_nll_nats"]),
      "GOLD_NLL_Q8":float(scores[1][i]["gold_nll_nats"]),
      "GOLD_NLL_BF16":float(scores[2][i]["gold_nll_nats"])}
  details.append(d)
  for label,value in (("kl4",kl4),("kl6",kl6),("l14",l1_4),("l16",l1_6)):
   byfam[family][label].append(value)
 k4=np.array([d["KL_BF16_to_Q4"] for d in details])
 k6=np.array([d["KL_BF16_to_Q8"] for d in details])
 l14=np.array([d["BYTE_L1_BF16_vs_Q4"] for d in details])
 l16=np.array([d["BYTE_L1_BF16_vs_Q8"] for d in details])
 fam={
 f:{"source_native_positions":len(v["kl4"]),
    "mean_KL_BF16_to_Q4":float(np.mean(v["kl4"])),
    "mean_KL_BF16_to_Q8":float(np.mean(v["kl6"])),
    "mean_byte_L1_Q4":float(np.mean(v["l14"])),
    "mean_byte_L1_Q8":float(np.mean(v["l16"]))}
 for f,v in byfam.items()
 }
 OUT.mkdir(mode=0o700)
 blob=b"".join((json.dumps(r,sort_keys=True,separators=(",",":"))+"\n").encode() for r in details)
 (OUT/"MATCHED_ROWS.jsonl").write_bytes(blob)
 report={
 "schema":"tensor64-posttrained-LFM-8B-full-native-Q4-Q8-BF16-precision-ladder-v1",
 "evidence":"REAL_POSTTRAINED_SOURCE_UNSPECULATED_NATIVE_GPU_FULL_LOGITS",
 "official_model_source":"LiquidAI/LFM2.5-8B-A1B",
 "official_posttrained_C1_prompt_token_ID_parity":"26/26 across Q4,Q8,BF16",
 "C1_source_role":"TRAIN, accepted for teacher scoring only",
 "source_scoring_approved":True,"student_training_approved":False,
 "native_full_logits_positions":ROWS,"native_vocab":WIDTH,
 "max_full_probability_mass_error":{k:stats[k]["max_full_mass_error"] for k in stats},
 "max_gold_nll_error":{k:stats[k]["max_nll_error"] for k in stats},
 "byte_target_eligibility_counts":{k:stats[k]["eligible"] for k in stats},
 "aligned_ordinary_candidate_positions":639,"terminal_diagnostics":21,
 "mean_KL_BF16_to_Q4_nats":float(k4.mean()),
 "p95_KL_BF16_to_Q4_nats":float(np.percentile(k4,95)),
 "mean_KL_BF16_to_Q8_nats":float(k6.mean()),
 "p95_KL_BF16_to_Q8_nats":float(np.percentile(k6,95)),
 "KL_mean_reduction_fraction_from_Q4_to_Q8":float(1-k6.mean()/k4.mean()),
 "mean_258byte_event_L1_BF16_vs_Q4":float(l14.mean()),
 "mean_258byte_event_L1_BF16_vs_Q8":float(l16.mean()),
 "Q4_Q8_BF16_eligibility_disagreements":sum(not(d["Q4_eligible"]==d["Q8_eligible"]==d["BF16_eligible"]) for d in details),
 "per_family":fam,
 "input_full_logits_sha256":{"Q4":sha(base[0]),"Q8":sha(base[1]),"BF16":sha(base[2])},
 "matched_row_receipt_sha256":hashlib.sha256(blob).hexdigest(),
 "dataset_quality_or_student_learning_measured":False}
 dest=OUT/"MANIFEST.json"
 with dest.open("x") as f:json.dump(report,f,indent=2,sort_keys=True)
 if sha(dest)!=hashlib.sha256(dest.read_bytes()).hexdigest() or sha(OUT/"MATCHED_ROWS.jsonl")!=report["matched_row_receipt_sha256"]:
  raise IOError("model comparison file hash mismatch")
 print(json.dumps({"full_native_positions":ROWS,"target_eligibility":report["byte_target_eligibility_counts"],
  "KL_BF16_Q4_mean":report["mean_KL_BF16_to_Q4_nats"],
  "KL_BF16_Q8_mean":report["mean_KL_BF16_to_Q8_nats"],
  "KL_mean_reduction_fraction":report["KL_mean_reduction_fraction_from_Q4_to_Q8"],
  "mean_byte_L1_Q4":report["mean_258byte_event_L1_BF16_vs_Q4"],
  "mean_byte_L1_Q8":report["mean_258byte_event_L1_BF16_vs_Q8"],
  "eligibility_disagreements":report["Q4_Q8_BF16_eligibility_disagreements"],
  "manifest_sha256":sha(dest)}))
if __name__=="__main__":main()

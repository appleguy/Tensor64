"""Synthetic 65,536-way original old-LFM2 → Ultra16K probability projector.

No model inference, private text, GPU or source-role promotion.
"""
from __future__ import annotations
import argparse,hashlib,json,math,random
from pathlib import Path
import numpy as np

MAP=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/lfm24_teacher_public_tokenizers_v1/OLDER_LFM2_FIRSTHOP_V1/OLD_LFM2_TO_ULTRA_FIRSTHOP_MAP_V1.json")
SHA="ebcf4772daf340c6f1715fdd2fa6804625d4ab4a913b233c68ab474fe12a2ec4"
WIDTH=65536
OUT=16385
BOS=1
PAD=0
EOS=7
RESIDUAL=16384

def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for data in iter(lambda:f.read(1<<20),b""):h.update(data)
 return h.hexdigest()

def source_softmax(logits,temperature):
 if logits.shape!=(WIDTH,) or temperature<=0 or np.isnan(logits).any() or np.isposinf(logits).any():
  raise ValueError("Invalid full source logits")
 scaled=logits/temperature
 finite=np.isfinite(scaled)
 if not finite.any():raise ValueError("No finite source output classes")
 x=np.zeros(WIDTH,dtype=np.float64)
 x[finite]=np.exp(scaled[finite]-np.max(scaled[finite]))
 z=float(x.sum(dtype=np.float64))
 if not math.isfinite(z) or z<=0:raise ValueError("Native softmax normalization failed")
 return x/z

def project(probs,mapping):
 if probs.shape!=(WIDTH,) or not np.isfinite(probs).all() or np.any(probs<0):
  raise ValueError("Invalid source probability vector")
 if mapping.shape!=(WIDTH,) or mapping.dtype.kind not in "iu":
  raise ValueError("Invalid indexed mapping")
 target=np.bincount(mapping,weights=probs,minlength=OUT)
 if target.shape!=(OUT,) or np.any(target<0) or target[1]!=0.:
  raise ValueError("Ultra PAD1 or output width violated")
 return target

def oracle(probs,mapping):
 result=[0.]*OUT
 for idx,pr in zip(mapping.tolist(),probs.tolist()):
  result[idx]+=pr
 return np.asarray(result,dtype=np.float64)

def run():
 ap=argparse.ArgumentParser()
 ap.add_argument("--output",type=Path,required=True)
 a=ap.parse_args()
 if a.output.exists():raise FileExistsError("Result already exists (create-only)")
 if sha(MAP)!=SHA:raise ValueError("Original source map changed")
 obj=json.loads(MAP.read_text(encoding="utf8"))
 mapping=np.asarray(obj["source_to_student_or_residual"],dtype=np.int32)
 if mapping[EOS]!=0 or mapping[PAD]!=RESIDUAL or mapping[BOS]!=RESIDUAL:
  raise ValueError("Original old LFM2 native specials drift")
 # The original model uses BPE slots 0..64399; its two added IDs
 # beyond those slots occupy 64400 and 64401. The remaining 1134 full-head
 # output rows are orphans with explicit residual probability.
 orphans=list(range(64402,WIDTH))
 if len(orphans)!=1134 or any(mapping[idx]!=RESIDUAL for idx in orphans):
  raise ValueError("Original output orphans not 1134")
 tests=[]
 for seed in (20261102,20261103,20261104):
  rng=np.random.default_rng(seed)
  original=rng.normal(loc=-2.,scale=3.,size=WIDTH).astype(np.float64)
  for temp in (.5,1.,2.):
   tests.append((f"random_{seed}_T{temp}",original,temp,None))
 base=np.zeros(WIDTH,dtype=np.float64)-40.
 for name,idx,mask in (("EOS7_mass",EOS,None),
                       ("native_PAD0_residual",PAD,None),
                       ("orphan_residual",orphans[-1],None),
                       ("native_PAD0_masked",EOS,PAD)):
  probe=base.copy()
  probe[idx]=15.
  if mask is not None:
   probe[mask]=float("-inf")
  tests.append((name,probe,1.,mask))
 results={}
 for name,logits,temperature,masked in tests:
  probs=source_softmax(logits,temperature)
  full=project(probs,mapping)
  naive=oracle(probs,mapping)
  if abs(float(probs.sum())-1)>2e-12 or abs(float(full.sum())-1)>2e-12:
   raise ValueError("Full-output mass not conserved")
  error=float(np.max(np.abs(naive-full)))
  if error>1e-11:
   raise ValueError("Independent projection mismatch")
  if masked is not None and probs[masked]!=0:
   raise ValueError("Native PAD0 excluded test failed")
  if name=="EOS7_mass" and full[0]<.999:
   raise ValueError("Native EOS not reaching Ultra EOS0")
  if name in ("native_PAD0_residual","orphan_residual") and full[-1]<.999:
   raise ValueError("Native residual mass not preserved")
  results[name]={"source_sum":float(probs.sum()),"output_sum":float(full.sum()),
     "max_independent_abs_error":error,
     "student_PAD1_mass":float(full[1]),
     "UltraEOS0_mass":float(full[0]),
     "explicit_residual_mass":float(full[-1]),
     "full_classes":WIDTH,"target_classes_including_residual":OUT}
 result={"schema":"tensor64-older-lfm2-24B-synthetic-65536-projector-v1",
  "model_weights_used":False,"teacher_logits_used":False,"GPU_used":False,
  "student_training_authorized":False,
  "source_map_sha256":SHA,
  "frozen_plan_sha256":sha(Path(__file__).with_name("PLAN_NUMERIC_PROJECTOR.md")),
  "cases":results,"case_count":len(tests),
  "source_native_EOS_id":7,"source_native_PAD_id":0,"student_PAD_id":1,
  "student_residual_id":RESIDUAL,
  "full_source_softmax_before_any_topK":True,
  "numeric_precision":"float64",
  "limitations":["Synthetic logits not a model accuracy, speed, quantization or quality test",
    "Full 16K first-hop categories overlap canonical multi-token completion events",
    "Source rights and actual C1/KD training roles unchanged"],
  }
 a.output.parent.mkdir(parents=True,exist_ok=True)
 with a.output.open("x",encoding="utf8") as f:
  json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
 if json.loads(a.output.read_text(encoding="utf8"))!=result:
  raise IOError("Output result differs on readback")
 print("OLD_LFM2_PROJECTION_SYNTHETIC_OK",json.dumps({
   "sha256":sha(a.output),"cases":len(tests),
   "max_independent_abs_error":max(x["max_independent_abs_error"] for x in results.values()),
   "mass_error_max":max(abs(x["output_sum"]-1) for x in results.values()),
   "EOS_case":results["EOS7_mass"]["UltraEOS0_mass"],
   "PAD_residual_case":results["native_PAD0_residual"]["explicit_residual_mass"],
   "full_width":WIDTH,"source_role":"SYNTHETIC_ONLY"},sort_keys=True))
if __name__=="__main__":run()

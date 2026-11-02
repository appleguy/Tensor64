"""Independent original-merge/ASCII/readback and design-only selection verifier.

Only reads model tokenizers and aggregate metrics; no raw private source text.
No model inference or GPU.
"""
from __future__ import annotations

import argparse,hashlib,json,math
from pathlib import Path
from tokenizers import Tokenizer

EXPECTED_SHA="86e7d7dc2bc06514eaec3ec31ed0628ac5acaa69d3ccf9cc5f581eb42feb1a5c"
EXPECTED={
 "Nemotron35":"b2a2ee2f3fabfdd2c829d0e081f2b4a7e8d8fa7f570fbe443dbd7ae8f23168bd",
 "Groot19":"8c24ad57ada7266a791820ce331179fc3d0a878c3099e053bd8f7de3bb454562",
 "Qwen36":"52f9e8fdf685489f45361764e0852de03b42f384f8e189e0b0274a62fa4abb86",
 "LingTiny":"00ae7fd36781616d4b4bfb5da7aeb1f859e9538e8eaebbc49bba8d2293ab7a62",
}
SOURCE_SHA={
 "Nemotron35":"623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7",
 "Groot19":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
 "Qwen36":"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
 "LingTiny":"40fb9d7d7795b8bd305aeff39ce9963f3f450915b9553f2938e009be9a1fed60",
}
SOURCE_FILES={
 "Nemotron35":Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/teacher_landscape_20261023/downloads/nemotron-3.5-lightning-30B-A3B-Base/tokenizer.json"),
 "Groot19":Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/teacher_landscape_20261023/downloads/qwen3.6-35B-A3B/tokenizer.json"),
 "Qwen36":Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/teacher_landscape_20261023/downloads/qwen3.6-35B-A3B/tokenizer.json"),
 "LingTiny":Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/lfm24_teacher_public_tokenizers_v1/Ling3tiny_ORIGINAL.tokenizer.json"),
}
SPLITS={"webdomain_diagnostic":1670,"wikipedia_diagnostic":2500,"legacy_713":713}
PROFILES=("rank_asc","frequency_closure","length_closure")


def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()


def inv_bytelevel():
 b=list(range(33,127))+list(range(161,173))+list(range(174,256))
 cp=b[:]
 for x in range(256):
  if x not in b:
   b.append(x);cp.append(256+len(cp)-188)
 d=dict(zip(map(chr,cp),b))
 if set(d.values())!=set(range(256)):
  raise ValueError("ByteLevel inverse alphabet changed")
 return d


def parse(x):
 if isinstance(x,list):
  if len(x)!=2:raise ValueError("Original teacher merge malformed")
  return x[0],x[1]
 if isinstance(x,str):
  pieces=x.split(" ",1)
  if len(pieces)!=2:raise ValueError("Original teacher merge malformed")
  return pieces
 raise ValueError("Unknown native source BPE merge type")


def verify():
 ap=argparse.ArgumentParser()
 ap.add_argument("--dir",required=True,type=Path)
 args=ap.parse_args()
 agg=args.dir/"FOUR_MODEL_MERGE_OPTIMIZATION_RESEARCH_V1.json"
 if sha(agg)!=EXPECTED_SHA:raise ValueError("Source-pinned aggregate SHA differs")
 report=json.loads(agg.read_text(encoding="utf8"))
 if (report["active_model_count"]!=4 or
     report["source_train_role_authorized"] is not False or
     report["semantic_disjoint_certified"] is not False or
     report["frozen_Ultra_as_historical_control"] is not True or
     report["old_Ultra_only_baseline_allowed"] is not False or
     report["GPU_used"] is not False or
     report["new_student_head_trained"] is not False or
     report["selected_on_independent_diagnostics"] is not False or
     report["source_design_documents"]!=22830 or
     report["design_train_docs"]!=20499 or report["design_tune_docs"]!=2331):
  raise ValueError("Owner directive/source split not satisfied")
 if set(report["model_specific_artifact_sha256"])!=set(EXPECTED) or (
     report["model_specific_artifact_sha256"]!=EXPECTED):
  raise ValueError("Expected four distinct original model student artifacts missing")
 if len(set(EXPECTED.values()))!=4:
  raise ValueError("One model's student tokenizer reused")
 if set(report["diagnostic_counts"])!=set(SPLITS):
  raise ValueError("Missing diagnostic family")
 byte=inv_bytelevel()
 source_cache={}
 verdict={}
 for model,pin in EXPECTED.items():
  p=args.dir/(model+"_ASCII16K_TEACHER_OPTIMIZED_UNTRAINED.tokenizer.json")
  if sha(p)!=pin:raise ValueError("Exact optimized new candidate source SHA drift")
  tok=Tokenizer.from_file(str(p))
  d=json.loads(p.read_text(encoding="utf8"))
  vocab=d["model"]["vocab"]
  added={int(x["id"]):x["content"] for x in d["added_tokens"]}
  if (len(vocab)!=16384 or set(vocab.values())!=set(range(16384)) or
      added!={0:"<|endoftext|>",1:"<|pad|>"} or
      d.get("normalizer") is not None or
      len(d["model"]["merges"])!=16126):
   raise ValueError("Student native ID/merge/special budget violated")
  if tok.get_vocab_size(with_added_tokens=True)!=16384:
   raise ValueError("Source native tokenizer serialized width drift")
  bases=set()
  learned=0
  for symbol,idx in vocab.items():
   if idx in (0,1):continue
   try:raw=bytes(byte[ch] for ch in symbol)
   except KeyError:raise ValueError("Not ByteLevel source token")
   if len(raw)==1:bases.add(raw[0])
   else:
    learned+=1
    if any(x>=128 for x in raw):
     raise ValueError("International/high byte present in learned merge")
  if bases!=set(range(256)) or learned!=16126:
   raise ValueError("256 base raw bytes / 16126 learned pieces requirement broken")
  src_p=SOURCE_FILES[model]
  if sha(src_p)!=SOURCE_SHA[model]:
   raise ValueError("Pinned original teacher tokenizer SHA drift")
  source=source_cache.setdefault(str(src_p),
       json.loads(src_p.read_text(encoding="utf8")))
  original_rank={}
  for rank,row in enumerate(source["model"]["merges"]):
   a,b=parse(row)
   original_rank.setdefault((a,b),rank)
  order=[]
  closed=set(k for k,v in vocab.items() if v not in (0,1) and
             len(bytes(byte[c] for c in k))==1)
  for merge in d["model"]["merges"]:
   left,right=parse(merge)
   if (left,right) not in original_rank:
    raise ValueError("New merge invented outside original teacher")
   if left not in closed or right not in closed:
    raise ValueError("Selected merge not independently dependency-closed")
   result=left+right
   if result not in vocab or result in closed:
    raise ValueError("Merge output missing or duplicated")
   closed.add(result)
   order.append(original_rank[(left,right)])
  if order!=sorted(order) or len(closed)!=16382:
   raise ValueError("Teacher order changed or student missing reachable piece")
  for sentence in ("a,b: x_1"," \t\nfoo","é e\u0301","東京","🙂","A\x00B"):
   enc=tok.encode(sentence,add_special_tokens=False)
   if tok.decode(enc.ids,skip_special_tokens=False)!=sentence:
    raise ValueError("Unicode/ASCII roundtrip failed for candidate")
  outcome=report["results"][model]
  if set(outcome["design_tune_profiles"])!=set(PROFILES):
   raise ValueError("Missing one predeclared source selection profile")
  chosen=outcome["chosen_profile_frozen_before_external_diagnostics"]
  values=[(profile,rec["tune"]["predeclared_design_score"])
          for profile,rec in outcome["design_tune_profiles"].items()]
  if any(not math.isfinite(sc) for _,sc in values):
   raise ValueError("Design objective not finite")
  if (outcome["design_tune_profiles"][chosen]["tune"]["predeclared_design_score"]<
       max(x[1] for x in values)-1e-8):
   raise ValueError("Selected profile was not the best on DESIGN ONLY")
  if outcome["chosen_candidate_sha256"]!=pin or len(outcome["independent_diagnostics"])!=3:
   raise ValueError("Selected original source SHA/diagnostic coverage mismatch")
  for split,n in SPLITS.items():
   d=outcome["independent_diagnostics"][split]
   if d["docs"]!=n or not (0<d["C_s"]<=1 and 0<d["C_t"]<=1 and 0<d["compression_ratio_vs_historical"]<2):
    raise ValueError("Invalid original diagnostic metric")
   delta=d["C_s"]-d["Ultra_historical_C_s"]
   if abs(delta-d["C_s_delta_vs_historical"])>1e-12:
    raise ValueError("Source diagnostic arithmetic mismatch")
   if abs(d["source_ASCII_bytes"]/d["student_tokens"]-d["student_bytes_per_token"])>1e-12:
    raise ValueError("Source student byte denominator mismatch")
   if abs(d["Ultra_historical_control_tokens"]/d["student_tokens"]-
          d["compression_ratio_vs_historical"])>1e-12:
    raise ValueError("Control compression ratio mismatch")
   lo,hi=d["bootstrap_95_Cs_delta_vs_historical"]
   if not lo<=delta<=hi:
    raise ValueError("Observed C_s not within paired bootstrap interval")
  verdict[model]={
    "selected":chosen,
    "candidate_SHA256":pin,
    "source_original_merge_order_monotonic":True,
    "learned_ASCII_merges":learned,
    "teacher_specific_domain_weights":outcome["design_prior_weights_by_source_dataset"],
    "wikipedia_Cs_delta_vs_historical_pp":100*outcome["independent_diagnostics"]["wikipedia_diagnostic"]["C_s_delta_vs_historical"],
    "web_Cs_delta_vs_historical_pp":100*outcome["independent_diagnostics"]["webdomain_diagnostic"]["C_s_delta_vs_historical"],
  }
 print("FOUR_DISTINCT_TEACHER_STUDENTS_INDEPENDENT_OK",json.dumps({
  "aggregate_SHA256":sha(agg),
  "model_count":4,
  "owner_frozen_only_forbidden":True,
  "new_students_untrained":True,
  "results":verdict,
  "raw_private_corpus_read":False,
  "GPU_used":False},sort_keys=True))


if __name__=="__main__":
 verify()

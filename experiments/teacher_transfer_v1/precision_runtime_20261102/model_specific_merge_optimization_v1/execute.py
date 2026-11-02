"""Execute per-active-model source-weighted, dependency-closed ASCII BPE search.

Research-only tokenizer design. No GPU, teacher weights, C1, user text export,
student-training/data-rights permission, or modification of original tokens.
"""
from __future__ import annotations
import argparse,hashlib,json,os,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
PARENT=HERE.parents[1]/"precision_runtime_20261101"
sys.path.insert(0,str(PARENT/"ascii16k_constrained_v1"))
import run as native
from merge_optimizer import optimize

PRIVATE=Path("/Volumes/NVM/Tensor64-Private/working/training_panel")
D=PRIVATE/"distillation_tokenizer_20261022"
PANEL=D/"lineage_ascii_v2"
T=D/"teacher_landscape_20261023/downloads"
NATIVE={
 "Nemotron35":(T/"nemotron-3.5-lightning-30B-A3B-Base/tokenizer.json",
               "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7"),
 "Groot19":(T/"qwen3.6-35B-A3B/tokenizer.json",
              "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
 "Qwen36":(T/"qwen3.6-35B-A3B/tokenizer.json",
             "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
 "LingTiny":(D/"lfm24_teacher_public_tokenizers_v1/Ling3tiny_ORIGINAL.tokenizer.json",
              "40fb9d7d7795b8bd305aeff39ce9963f3f450915b9553f2938e009be9a1fed60"),
}
ULTRA=(PRIVATE/"ultra16k_native_20261030_v3/direct/tokenizer.json",
       "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98")
LEGACY=(D/"ascii_only_diagnostics_20261101/ascii_only_train_role_713.jsonl",
        "d2276d79e0fc6e0222181fec86966e7370c00131e5a572d2222a5f8859b93d00")
PANEL_PIN="b79f04891ceff6cb2f7ba589a06ae9705bde67eaa740b8d47f03dd16b75fd831"
SOURCE_PIN={
 "design":"4427edf42ad1e442d546f25c787ad424ecfe4e9450dae126f5006f53170f9f26",
 "webdomain_diagnostic":"25e58e3c92b94640917f9b3a0260dee46a1d1a1e090523171b27f328c6df0b41",
 "wikipedia_diagnostic":"b9031e1a516669604fccbef4479d491b55b4bdb13f1eff8480898d8d0f2ee377",
}
DOMAIN_WEIGHTS={
 "Nemotron35":{"fineweb":1.,"dclm":1.,"cosmopedia":1.,"finemath":1.},
 "Groot19":{"fineweb":.7,"dclm":.8,"cosmopedia":1.4,"finemath":2.},
 "Qwen36":{"fineweb":1.5,"dclm":1.5,"cosmopedia":1.,"finemath":.75},
 "LingTiny":{"fineweb":.9,"dclm":1.1,"cosmopedia":1.2,"finemath":1.},
}
PROFILES=("rank_asc","frequency_closure","length_closure")
NBOOT=2000
RNG_SEED=20261102


def sha(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):
   h.update(b)
 return h.hexdigest()


def rows(path,digest,role):
 if sha(path)!=digest:raise ValueError("Private research source SHA changed")
 records=[json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
 if any(not r.get("text","").isascii() or r.get("source_role")!=
       ("train" if role=="legacy_713" else "research_only_tokenizer") or
        (role!="legacy_713" and r.get("diagnostic_split")!=role) for r in records):
  raise ValueError("Original ASCII/source roles are not stable")
 return records


def split_design(records):
 train=[];tune=[]
 groups={}
 for r in records:
  group=r["source_group_hash"]
  if group in groups:
   decision=groups[group]
  else:
   decision=int(hashlib.sha256(group.encode("utf8")).hexdigest()[:16],16)%10==0
   groups[group]=decision
  (tune if decision else train).append(r)
 if len(train)<19000 or len(tune)<1200:
  raise ValueError("Source-group design train/tune split underpopulated")
 if {r["source_group_hash"] for r in train}&{r["source_group_hash"] for r in tune}:
  raise ValueError("Source-group leakage across design tuning")
 return train,tune


def native_train_frequency(rows,tok,doc,model):
 # Weight teacher-native piece usage by model's predeclared source-family priors.
 special_ids={int(x["id"]) for x in doc.get("added_tokens",[])}
 out=Counter()
 exclusions=Counter()
 for row in rows:
  text=row["text"]
  try:
   enc=tok.encode(text,add_special_tokens=False)
   if special_ids&set(enc.ids):
    exclusions["native_special_encoded"]+=1
    continue
   pieces=[native.piece_bytes(p) for p in enc.tokens]
   if not pieces or any(raw is None or not raw for raw in pieces) or b"".join(pieces)!=text.encode("ascii"):
    exclusions["not_byte_exact"]+=1
    continue
  except (ValueError,KeyError):
   exclusions["source_tokenization_error"]+=1
   continue
  weight=DOMAIN_WEIGHTS[model][row["source_dataset"]]
  for glyph,raw in zip(enc.tokens,pieces):
   if len(raw)>1 and all(b<128 for b in raw):
    out[glyph]+=weight
 if len(out)<16126:
  raise ValueError("Too few distinct ordinary teacher pieces emitted in design corpus")
 if sum(exclusions.values())>len(rows)*.01:
  raise ValueError("More than 1% of source training data excluded")
 return out,dict(exclusions)


def measures(student_tok,student_doc,teacher_tok,teacher_doc,strings,baseline_tok,baseline_doc,bootstrap=False):
 src=[];stu=[];control=[]
 for text in strings:
  src.append(native.encode_exact(teacher_tok,teacher_doc,text))
  stu.append(native.encode_exact(student_tok,student_doc,text))
  control.append(native.encode_exact(baseline_tok,baseline_doc,text))
 cnt=len(strings)
 s=sum(map(len,stu));t=sum(map(len,src));c=sum(map(len,control))
 if not all((cnt,s,t,c)):
  raise ValueError("Missing original model tokenization")
 aligned=sum(len(native.endpoints(a)&native.endpoints(b)) for a,b in zip(stu,src))
 old_aligned=sum(len(native.endpoints(a)&native.endpoints(b)) for a,b in zip(control,src))
 sz=sum(len(text.encode("ascii")) for text in strings)
 candidate_ordinary=native.ordinary_vocab_bytes(student_doc)
 observed=sum(sum(p in candidate_ordinary for p in x) for x in src)
 out={
   "docs":cnt,"source_ASCII_bytes":sz,
   "teacher_tokens":t,"student_tokens":s,"Ultra_historical_control_tokens":c,
   "C_s":aligned/s,
   "C_t":aligned/t,
   "O_t_teacher_token_occurrence":observed/t,
   "student_bytes_per_token":sz/s,
   "Ultra_historical_C_s":old_aligned/c,
   "Ultra_historical_bytes_per_token":sz/c,
   "C_s_delta_vs_historical":aligned/s-old_aligned/c,
   "compression_ratio_vs_historical":c/s,
 }
 if bootstrap:
  sa=np.asarray([len(x) for x in stu],dtype=np.float64)
  sb=np.asarray([len(x) for x in control],dtype=np.float64)
  a=np.asarray([len(native.endpoints(x)&native.endpoints(z)) for x,z in zip(stu,src)],dtype=np.float64)
  b=np.asarray([len(native.endpoints(x)&native.endpoints(z)) for x,z in zip(control,src)],dtype=np.float64)
  rng=np.random.default_rng(RNG_SEED)
  vals=[]
  for k in range(0,NBOOT,100):
   indices=rng.integers(0,cnt,(100,cnt))
   vals.extend((a[indices].sum(1)/sa[indices].sum(1)-
                b[indices].sum(1)/sb[indices].sum(1)).tolist())
  out["bootstrap_95_Cs_delta_vs_historical"]=[float(v) for v in np.percentile(vals,[2.5,97.5])]
 return out


def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--out",required=True,type=Path)
 opts=ap.parse_args()
 if opts.out.exists():raise FileExistsError("Never overwrite prior source-pinned optimization")
 started=time.monotonic()
 man=PANEL/"PANEL_MANIFEST_V2.json"
 if sha(man)!=PANEL_PIN:raise ValueError("Original private manifest SHA drift")
 body=json.loads(man.read_text(encoding="utf8"))
 if body["source_train_role_authorized"] or body["semantic_disjoint_certified"]:
  raise ValueError("Original rights or semantic gate unexpectedly changed")
 for n,(p,dig) in {**NATIVE,"Ultra":ULTRA,"Legacy":LEGACY}.items():
  if sha(p)!=dig:raise ValueError("Original source data/tokenizer SHA drift: "+n)
 all_design=rows(PANEL/"design.jsonl",SOURCE_PIN["design"],"design")
 if len(all_design)!=22830:raise ValueError("Original design docs count changed")
 train,tune=split_design(all_design)
 print("SPLIT_LOCKED",json.dumps({"original_design":len(all_design),"train":len(train),
       "internal_source_group_tune":len(tune)},sort_keys=True),flush=True)
 originals={key:(Tokenizer.from_file(str(path)),json.loads(path.read_text(encoding="utf8")))
            for key,(path,_) in NATIVE.items()}
 control=(Tokenizer.from_file(str(ULTRA[0])),json.loads(ULTRA[0].read_text(encoding="utf8")))
 private_results={}
 chosen={}
 # Rank ONLY on original design (group-blocked internal tuning); do not touch
 # web/wiki until all four profile selections are frozen in memory.
 for model in NATIVE:
  teacher_tok,teacher_doc=originals[model]
  freq,exclusion=native_train_frequency(train,teacher_tok,teacher_doc,model)
  profiles={}
  best=None
  tuning=[r["text"] for r in tune]
  for profile in PROFILES:
   candidate,candidate_doc,metadata=optimize(teacher_doc,native,freq,profile)
   metric=measures(candidate,candidate_doc,teacher_tok,teacher_doc,
                   tuning,*control,bootstrap=False)
   metric["predeclared_design_score"]=(
       metric["C_s"]+.25*(metric["compression_ratio_vs_historical"]-1))
   profiles[profile]={"tune":metric,"design_merge_selection_metadata":metadata}
   order=(metric["predeclared_design_score"],metric["C_s"],
          metric["student_bytes_per_token"],-PROFILES.index(profile))
   if best is None or order>best[0]:
    best=(order,profile,candidate,candidate_doc)
  if best is None:
   raise ValueError("No design-qualified merge closure candidate")
  _,pick,tokenizer,doc=best
  chosen[model]=(pick,tokenizer,doc)
  private_results[model]={
   "native_original_model_source_SHA256":NATIVE[model][1],
   "design_prior_weights_by_source_dataset":DOMAIN_WEIGHTS[model],
   "training_excluded_documents":exclusion,
   "original_weighted_teacher_piece_type_count":len(freq),
   "design_tune_profiles":profiles,
   "chosen_profile_frozen_before_external_diagnostics":pick,
   "trained_student_weights":False,
   "student_training_authorized":False,
  }
  print("DESIGN_FROZEN",json.dumps({"model":model,"chosen_profile":pick,
       "objective":profiles[pick]["tune"]["predeclared_design_score"],
       "training_exclusions":exclusion,
       "time_seconds":round(time.monotonic()-started,1)},sort_keys=True),flush=True)
 # Ensure Qwen/Groot student designs differ substantially in intended priors;
 # never relabel byte-identical student tokenizer as independently optimized.
 if chosen["Groot19"][2]["model"]["vocab"]==chosen["Qwen36"][2]["model"]["vocab"]:
  raise ValueError("Qwen/Groot separately intended optimization produced identical student vocabulary")
 # Only after all design picks are frozen, inspect independent diagnostic texts.
 diagnostics={
  "webdomain_diagnostic":rows(PANEL/"webdomain_diagnostic.jsonl",SOURCE_PIN["webdomain_diagnostic"],"webdomain_diagnostic"),
  "wikipedia_diagnostic":rows(PANEL/"wikipedia_diagnostic.jsonl",SOURCE_PIN["wikipedia_diagnostic"],"wikipedia_diagnostic"),
  "legacy_713":rows(LEGACY[0],LEGACY[1],"legacy_713"),
 }
 for name,source_rows in diagnostics.items():
  for model,(profile,tok,doc) in chosen.items():
   teacher,teacher_doc=originals[model]
   metric=measures(tok,doc,teacher,teacher_doc,[x["text"] for x in source_rows],
       *control,bootstrap=True)
   private_results[model].setdefault("independent_diagnostics",{})[name]=metric
   print("DIAGNOSTIC",json.dumps({
     "model":model,"split":name,"profile":profile,
     "student_Cs":round(metric["C_s"],6),
     "control_Cs":round(metric["Ultra_historical_C_s"],6),
     "bytes_per_token":round(metric["student_bytes_per_token"],6),
     "comp_ratio":round(metric["compression_ratio_vs_historical"],6)},sort_keys=True),flush=True)
 # Store only after the full strict source-independent study completes.
 umask=os.umask(0o077)
 try:
  opts.out.mkdir(parents=True,mode=0o700)
 finally:
  os.umask(umask)
 candidate_pins={}
 for model,(profile,tok,doc) in chosen.items():
  file=opts.out/(model+"_ASCII16K_TEACHER_OPTIMIZED_UNTRAINED.tokenizer.json")
  with file.open("x",encoding="utf8") as f:
   json.dump(doc,f,ensure_ascii=False,sort_keys=True);f.write("\n")
  if Tokenizer.from_file(str(file)).get_vocab_size(with_added_tokens=True)!=16384:
   raise ValueError("Selected optimized student serialized ID count drift")
  candidate_pins[model]=sha(file)
  private_results[model]["chosen_candidate_sha256"]=candidate_pins[model]
 if len(set(candidate_pins.values()))!=4:
  raise ValueError("Four active teachers do not have four genuinely distinct optimized vocabularies")
 result={
  "schema":"tensor64-four-model-domainweighted-native-merge-closure-ASCII16K-v1",
  "predeclared_plan_sha256":sha(HERE/"PLAN.md"),
  "original_panel_manifest_sha256":PANEL_PIN,
  "source_train_role_authorized":False,
  "semantic_disjoint_certified":False,
  "old_Ultra_only_baseline_allowed":False,
  "frozen_Ultra_as_historical_control":True,
  "active_model_count":4,
  "model_source_tokenizer_pins":{k:v[1] for k,v in NATIVE.items()},
  "model_specific_artifact_sha256":candidate_pins,
  "source_design_documents":len(all_design),
  "design_train_docs":len(train),
  "design_tune_docs":len(tune),
  "source_group_blocked_design_tuning":True,
  "diagnostic_counts":{k:len(v) for k,v in diagnostics.items()},
  "design_profiles":list(PROFILES),
  "predeclared_design_score":"source_Cs + 0.25*(candidate_bytes_per_token/Ultra_historical_bytes_per_token-1)",
  "source_weight_priors":DOMAIN_WEIGHTS,
  "original_native_teacher_weights_loaded":False,
  "GPU_used":False,"new_student_head_trained":False,
  "selected_on_independent_diagnostics":False,
  "results":private_results,
  "elapsed_seconds":time.monotonic()-started,
  "limitations":[
    "These are four new, genuinely distinct optimized tokenizer vocabularies, NOT trained student heads",
    "Original model-specific Qwen/Groot BPE identical; different Qwen/Groot priors are hypotheses, not validated model probability preferences",
    "No teacher logits, no model quality, no cross-tokenizer exact continuation likelihood or measured GPU runtime",
    "Source train/tuning split by original source_group_hash; source-family diagnostics not semantic lockbox",
    "Private research-only text not approved for model training; any new 16K student needs fresh model/head training on licensed clean data",
    "Source original tokenizer normalization and special tokens remain untouched; student tokenizer normalizer removed to preserve UTF8 byte roundtrip"
  ],
  "retention_through":"2026-11-30",
 }
 aggregate=opts.out/"FOUR_MODEL_MERGE_OPTIMIZATION_RESEARCH_V1.json"
 with aggregate.open("x",encoding="utf8") as f:
  json.dump(result,f,indent=2,sort_keys=True,allow_nan=False);f.write("\n")
 if json.loads(aggregate.read_text(encoding="utf8"))!=result:
  raise IOError("Source research aggregate readback mismatch")
 print("FOUR_TEACHER_OPTIMIZER_COMPLETE",json.dumps({
   "aggregate_sha256":sha(aggregate),"candidate_SHA256":candidate_pins,
   "profiles":{k:v["chosen_profile_frozen_before_external_diagnostics"] for k,v in private_results.items()},
   "seconds":round(result["elapsed_seconds"],1),
   "new_student_heads_trained":False,"GPU_used":False},sort_keys=True),flush=True)

if __name__=="__main__":
 main()

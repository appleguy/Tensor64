"""ASCII16K active-teacher-specific pretokenizer BPE research on Mac CPU only.

Original teacher/student source tokenizers and private source texts are pinned.
Training uses only private 22,830 design rows (research only, NOT student
training); diagnostics are source-group blocked web/Wikipedia plus legacy 713.
No model weights, GPU, paid API, raw prompts or private per-document rows.
"""
from __future__ import annotations
import argparse,hashlib,json,os,sys,time
from pathlib import Path
from collections import defaultdict

import numpy as np
from tokenizers import Tokenizer
HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/"precision_runtime_20261101"
sys.path.insert(0,str(OLD/"ascii16k_constrained_v1"))
import run as native
sys.path.insert(0,str(OLD/"lineage_ascii_v2"))
import large_bpe_eval as prior

PRIVATE=Path("/Volumes/NVM/Tensor64-Private/working/training_panel")
BASE=PRIVATE/"distillation_tokenizer_20261022"
TEACHERS=BASE/"teacher_landscape_20261023/downloads"
INPUTS={
 "UltraControl":(PRIVATE/"ultra16k_native_20261030_v3/direct/tokenizer.json",
     "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"),
 "Nemotron":(TEACHERS/"nemotron-3.5-lightning-30B-A3B-Base/tokenizer.json",
     "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7"),
 "QwenGroot":(TEACHERS/"qwen3.6-35B-A3B/tokenizer.json",
     "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
 "Ling":(BASE/"lfm24_teacher_public_tokenizers_v1/Ling3tiny_ORIGINAL.tokenizer.json",
     "40fb9d7d7795b8bd305aeff39ce9963f3f450915b9553f2938e009be9a1fed60"),
}
ARCHIVED=BASE/"large_bpe_eval_v2_run02_lead_patch1"
ARCHIVE_TOKENIZERS={
 "ArchivedBalancedBPE":(ARCHIVED/"BalancedBPE_ASCII16K_UNTRAINED.tokenizer.json",
     "d236056fe2ea647f3e01c9ec878e894b310ac957c61650811302d0c09f1df2d7"),
 "ArchivedLFMPreTokBPE":(ARCHIVED/"LFMPreTokBPE_ASCII16K_UNTRAINED.tokenizer.json",
     "63e3b934154aedb197b9196435a9a83ddd5ec6a7e1d7e41c173047397e25da29"),
}
SPECS={"NemotronPreTokBPE":"Nemotron","QwenGrootPreTokBPE":"QwenGroot",
       "LingPreTokBPE":"Ling"}
EVAL_SPLITS=("webdomain_diagnostic","wikipedia_diagnostic","legacy_713")
NBOOT=2000
SEED=20261102
GATE={"min_compression_ratio_vs_Ultra":1.0,
      "min_multi_teacher_Cs_delta":-0.01,
      "min_own_teacher_Cs_delta":0.0,
      "multi_must_pass_both_diagnostics":True,
      "single_must_pass_both_diagnostics":True}


def sha(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for block in iter(lambda:f.read(1<<20),b""):h.update(block)
 return h.hexdigest()


def validate_source_inputs():
 for name,(path,digest) in {**INPUTS,**ARCHIVE_TOKENIZERS}.items():
  if not path.is_file() or sha(path)!=digest:
   raise ValueError("Pinned source tokenizer drift: "+name)
 # Prior panel code source and exact parent SHA assertions are independent of
 # student model and must reject any changed research/diagnostic roles.
 return prior.read_panels()


def new_candidate(source_tok,original_source,name,texts):
 # The teacher tokenizer object is ephemeral. The original on-disk teacher
 # normalizer/AddedTokens/output head never change.
 tok=Tokenizer.from_str(source_tok.to_str())
 tok.normalizer=None
 if tok.pre_tokenizer is None:
  raise ValueError("Source has no native pretokenizer: "+name)
 trained,doc=prior.train_tokenizer(texts,name,teacher=tok)
 selected=set(doc["model"]["vocab"])-{native.EOS,native.PAD}
 native.validate_child(doc,doc["model"]["merges"],selected)
 if doc.get("normalizer") is not None:
  raise ValueError("New student must not normalize raw Unicode bytes")
 for text in prior.UNICODE+(" \r\n\t \n","x\\u0301","日本語 中文 <ASCII>","A💡B"):
  native.encode_exact(trained,doc,text)
 # A negative injection test explicitly rejects a learned high-bit piece.
 corrupted=json.loads(json.dumps(doc,ensure_ascii=False))
 replacement=next(x for x in corrupted["model"]["vocab"]
                  if x not in (native.EOS,native.PAD)
                  and len(native.piece_bytes(x) or b"")>1)
 idx=corrupted["model"]["vocab"].pop(replacement)
 bad=next(iter(native.BYTE_TO_GLYPH.values()))+native.BYTE_TO_GLYPH[0xC3]
 corrupted["model"]["vocab"][bad]=idx
 try:
  native.validate_child(corrupted,corrupted["model"]["merges"],
                        set(corrupted["model"]["vocab"])-{native.EOS,native.PAD})
 except ValueError:
  pass
 else:
  raise ValueError("ASCII learned high-byte negative test did not reject")
 return trained,doc


def aggregate(stud,teacher,ordinary,bytes_total):
 student_tokens=sum(len(x) for x in stud)
 teacher_tokens=sum(len(x) for x in teacher)
 if student_tokens<=0 or teacher_tokens<=0:
  raise ValueError("Empty tokenizer output")
 aligned=sum(len(native.endpoints(x)&native.endpoints(t))
             for x,t in zip(stud,teacher))
 o=sum(sum(piece in ordinary for piece in t) for t in teacher)
 return {
  "source_documents":len(stud),"ascii_bytes":bytes_total,
  "student_tokens":student_tokens,"teacher_tokens":teacher_tokens,
  "shared_byte_end_positions":aligned,
  "C_s":aligned/student_tokens,
  "C_t":aligned/teacher_tokens,
  "O_t":o/teacher_tokens,
  "bytes_per_student_token":bytes_total/student_tokens,
  "teacher_tokens_per_student_token":teacher_tokens/student_tokens,
 }


def bootstrap_delta(stud,control,src):
 n=len(stud)
 if not (len(control)==n==len(src)):raise ValueError("Different source denominator")
 a=np.array([len(native.endpoints(s)&native.endpoints(t)) for s,t in zip(stud,src)],dtype=np.float64)
 b=np.array([len(native.endpoints(s)&native.endpoints(t)) for s,t in zip(control,src)],dtype=np.float64)
 as_=np.array([len(s) for s in stud],dtype=np.float64)
 bs_=np.array([len(s) for s in control],dtype=np.float64)
 rng=np.random.default_rng(SEED)
 draws=[]
 for _ in range(0,NBOOT,100):
  ix=rng.integers(0,n,(100,n))
  diff=a[ix].sum(1)/as_[ix].sum(1)-b[ix].sum(1)/bs_[ix].sum(1)
  draws.extend(diff.tolist())
 return [float(x) for x in np.percentile(draws,[2.5,97.5])]


def main():
 parser=argparse.ArgumentParser()
 parser.add_argument("--out",required=True,type=Path)
 opts=parser.parse_args()
 if opts.out.exists():raise FileExistsError("Research output create-only")
 started=time.monotonic()
 docs,manifest=validate_source_inputs()
 original_tok, original_doc={},{}
 for name,(path,digest) in INPUTS.items():
  original_tok[name]=Tokenizer.from_file(str(path))
  original_doc[name]=json.loads(path.read_text(encoding="utf8"))
 control={ "UltraControl":(original_tok["UltraControl"],original_doc["UltraControl"]) }
 for name,(path,_) in ARCHIVE_TOKENIZERS.items():
  doc=json.loads(path.read_text(encoding="utf8"))
  selected=set(doc["model"]["vocab"])-{native.EOS,native.PAD}
  native.validate_child(doc,doc["model"]["merges"],selected)
  control[name]=(Tokenizer.from_file(str(path)),doc)
 candidates={}
 for name,teacher in SPECS.items():
  candidates[name]=new_candidate(original_tok[teacher],original_doc[teacher],name,docs["design"])
  print("CANDIDATE_TRAINED",json.dumps({
    "name":name,"source_family":teacher,
    "student_vocab":len(candidates[name][1]["model"]["vocab"]),
    "teacher_original_SHA":INPUTS[teacher][1],
    "time_since_start":round(time.monotonic()-started,1)},sort_keys=True),flush=True)
 combined={**control,**candidates}
 ordinary={name:native.ordinary_vocab_bytes(doc) for name,(_,doc) in combined.items()}
 native_ordinary={name:native.ordinary_vocab_bytes(original_doc[name]) for name in SPECS.values()}
 outcomes={}
 for split in EVAL_SPLITS:
  source=docs[split]
  bytes_total=sum(len(x) for x in source)
  teachers={}
  for tname in SPECS.values():
   teachers[tname]=[native.encode_exact(original_tok[tname],original_doc[tname],text)
                    for text in source]
  student={}
  for name,(tokenizer,doc) in combined.items():
   student[name]=[native.encode_exact(tokenizer,doc,text) for text in source]
  result={}
  for name in combined:
   by_teacher={}
   for tname,tpieces in teachers.items():
    rec=aggregate(student[name],tpieces,ordinary[name],bytes_total)
    rec["student_vocab_overlap_with_native_teacher"]=len(
        ordinary[name]&native_ordinary[tname])/len(ordinary[name])
    if name!="UltraControl":
     baseline=aggregate(student["UltraControl"],tpieces,ordinary["UltraControl"],bytes_total)
     rec["C_s_delta_vs_Ultra"]=rec["C_s"]-baseline["C_s"]
     rec["compression_ratio_vs_Ultra"]=rec["bytes_per_student_token"]/baseline["bytes_per_student_token"]
     if split in EVAL_SPLITS:
      rec["paired_boot95_C_s_delta_vs_Ultra"]=bootstrap_delta(
            student[name],student["UltraControl"],tpieces)
    by_teacher[tname]=rec
   result[name]=by_teacher
  outcomes[split]={"documents":len(source),"ascii_bytes":bytes_total,"by_candidate":result}
  print("SPLIT_METRICS",json.dumps({
      "split":split,"n":len(source),
      "bytes_per_student_token":{k:round(v["Nemotron"]["bytes_per_student_token"],4)
                                 for k,v in result.items()},
      "C_s":{k:{t:round(d["C_s"],4) for t,d in v.items()} for k,v in result.items()}
  },sort_keys=True),flush=True)
 # Predeclared gates distinguish own-teacher from multi-teacher.
 gates={}
 for candidate,teacher in SPECS.items():
  all_failures=[]
  own_failures=[]
  for split in ("webdomain_diagnostic","wikipedia_diagnostic"):
   for family,rec in outcomes[split]["by_candidate"][candidate].items():
    if rec["compression_ratio_vs_Ultra"]<GATE["min_compression_ratio_vs_Ultra"]:
     all_failures.append(split+":compression")
     if family==teacher:own_failures.append(split+":compression")
    if rec["C_s_delta_vs_Ultra"]<GATE["min_multi_teacher_Cs_delta"]:
     all_failures.append(split+":"+family+":Cs")
    if family==teacher and rec["C_s_delta_vs_Ultra"]<GATE["min_own_teacher_Cs_delta"]:
     own_failures.append(split+":"+family+":Cs")
  gates[candidate]={
   "multi_teacher_structural_pass":not all_failures,
   "own_teacher_structural_pass":not own_failures,
   "failed_multi":sorted(set(all_failures)),
   "failed_single":sorted(set(own_failures)),
   "student_training_authorized":False,
   "new_untrained_embeddings_and_head_required":True
  }
 oldmask=os.umask(0o077)
 try:
  opts.out.mkdir(parents=True,mode=0o700)
 finally:os.umask(oldmask)
 sha_tokens={}
 for name,(_,doc) in candidates.items():
  path=opts.out/(name+"_ASCII16K_UNTRAINED.tokenizer.json")
  with path.open("x",encoding="utf8") as f:
   json.dump(doc,f,ensure_ascii=False,sort_keys=True);f.write("\n")
  if Tokenizer.from_file(str(path)).get_vocab_size(with_added_tokens=True)!=16384:
   raise ValueError("Serialized 16K source no longer 16,384 IDs")
  sha_tokens[name]=sha(path)
 report={
  "schema":"tensor64-active-teacher-native-pretokenizer-ASCII16K-v3",
  "host":"Scotts-Mac-Pro.local","GPU_used":False,
  "source_role":"PRIVATE_RESEARCH_ONLY_NOT_STUDENT_TRAINING",
  "panels_sha256":sha(prior.PANEL/"PANEL_MANIFEST_V2.json"),
  "source_train_role_authorized":False,
  "semantic_disjointness_certified":False,
  "original_native_student_teacher_SHA256":{k:v[1] for k,v in INPUTS.items()},
  "archived_source_tokenizers_SHA256":{k:v[1] for k,v in ARCHIVE_TOKENIZERS.items()},
  "new_student_tokenizers_SHA256":sha_tokens,
  "training_only_on_design_count":len(docs["design"]),
  "output_students_have_EOS0_PAD1_256_bases_and_16126_ASCII_merges":True,
  "source_teacher_normalizer_preserved_in_original":True,
  "student_normalizer_removed_if_source_NFC":True,
  "no_new_student_weights_trained":True,
  "research_gates":GATE,
  "gate_results":gates,
  "bootstrap_draws":NBOOT,"bootstrap_seed":SEED,
  "outcomes":outcomes,
  "elapsed_seconds":time.monotonic()-started,
  "limitations":[
   "Native teacher source tokenization and strict byte-level structural candidate evidence ONLY",
   "Does not compute true teacher probability mass, exact canonical student token likelihood or student quality",
   "Teacher-specific pretokenizers on corpus-trained BPE are not teacher-ordered merge prefixes",
   "Source web-domain and Wikipedia partitions blocked by recorded group only; not semantic lockbox",
   "Unicode bases retained to guarantee byte losslessness while 16126 merged pieces are ASCII raw bytes",
   "Any changed tokenizer requires new student embedding/head training with separately approved data"
  ],
  "retention":"Keep private tokenizers and original sources through at least 2026-11-30"
 }
 target=opts.out/"ACTIVE_TEACHER_ASCII16K_COMPARISON_V3.json"
 with target.open("x",encoding="utf8") as f:
  json.dump(report,f,indent=2,sort_keys=True,allow_nan=False);f.write("\n")
 if json.loads(target.read_text(encoding="utf8"))!=report:
  raise IOError("Aggregate score readback changed")
 print("ACTIVE_TEACHER_ASCII16K_DONE",json.dumps({
  "result_sha256":sha(target),"candidate_SHA":sha_tokens,
  "gates":gates,"elapsed_seconds":round(report["elapsed_seconds"],1),
  "counts":{s:len(docs[s]) for s in docs}},sort_keys=True),flush=True)


if __name__=="__main__":
 main()

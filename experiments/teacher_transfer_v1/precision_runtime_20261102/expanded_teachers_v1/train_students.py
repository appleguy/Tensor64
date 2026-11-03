#!/usr/bin/env python3
"""Design-only, teacher-native-piece ASCII16K BPE candidates for three new teachers.

Source-group design TRAIN/TUNE and immutable historical diagnostic roles.
No teacher model weights, logits, private text export or GPU use.
"""
from __future__ import annotations
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from collections import Counter
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import probe_native

PARENT=HERE.parent/"model_specific_merge_optimization_v1"
sys.path.insert(0,str(PARENT))
import execute as previous
native=previous.native

PRIVATE=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022")
STAGE=PRIVATE/"teacher_expansion_20261102"
OUT=STAGE/"selected_optimized_ascii16k_v1_run01"
PROBE_PIN="6955d103a464c22edf4cb58eb4590eda62839e1284ae362cb0640e390fb74bea"
NAME_MAP={
 "Mellum2":"Mellum2-12B-A2.5B-Instruct",
 "Gemma4":"gemma-4-26B-A4B",
 "Xing4":"Xing4.0-29B-A4B",
}
WEIGHTS={
 "Mellum2":{"fineweb":1.5,"dclm":1.4,"cosmopedia":0.9,"finemath":0.6},
 "Gemma4":{"fineweb":1.0,"dclm":1.1,"cosmopedia":1.2,"finemath":0.9},
 "Xing4":{"fineweb":1.3,"dclm":1.2,"cosmopedia":1.0,"finemath":0.7}
}
PROFILE_REGEX={"no_regex":False,"regex":True}
SOURCE_SAMPLE_DENOM=3
SAMPLE_CAP=96
RNG_SEED=20261102

def sha(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as file:
  for part in iter(lambda:file.read(1<<20),b""):
   h.update(part)
 return h.hexdigest()

def load_source(name):
 p=STAGE/NAME_MAP[name]/("tokenizer.model" if name=="Xing4" else "tokenizer.json")
 probe=json.loads((HERE/"SOURCE_PROBE.json").read_text(encoding="utf-8"))
 if sha(HERE/"SOURCE_PROBE.json")!=PROBE_PIN or sha(p)!=probe[name]["source_sha256"]:
  raise ValueError("Source original tokenizer/probe SHA changed")
 if name=="Xing4":
  import sentencepiece as spm
  from sentencepiece import sentencepiece_model_pb2 as proto
  model=spm.SentencePieceProcessor(model_file=str(p))
  doc=proto.ModelProto()
  doc.ParseFromString(p.read_bytes())
  ordinary={i for i,x in enumerate(doc.pieces) if
            x.type in (proto.ModelProto.SentencePiece.NORMAL,proto.ModelProto.SentencePiece.BYTE,
                       proto.ModelProto.SentencePiece.USER_DEFINED)}
  return {"kind":"spm","model":model,"ordinary_ids":ordinary,"file_sha256":sha(p)}
 doc=json.loads(p.read_text(encoding="utf-8"))
 specials={int(r["id"]) for r in doc.get("added_tokens",[]) if r.get("special")}
 return {"kind":"hf","model":Tokenizer.from_file(str(p)),
         "ordinary_ids":set(doc["model"]["vocab"].values())-specials,
         "file_sha256":sha(p)}

def native_pieces(src,text):
 if not text.isascii():
  raise ValueError("Source original text not strict ASCII")
 model=src["model"]
 if src["kind"]=="spm":
  imm=model.encode_as_immutable_proto(text)
  ids=[v.id for v in imm.pieces]
  parts=[text[v.begin:v.end] for v in imm.pieces]
  decoded=model.decode(ids)
 else:
  enc=model.encode(text,add_special_tokens=False)
  ids=list(enc.ids)
  decoded=model.decode(ids,skip_special_tokens=False)
  if src["kind"]=="hf" and len(enc.offsets)==len(ids):
   maybe=[text[a:b] for a,b in enc.offsets]
   if "".join(maybe)==text:
    parts=maybe
   else:
    # Mellum Digit+ByteLevel uses trim_offsets; per-token decoder is exact.
    parts=[model.decode([i],skip_special_tokens=False) for i in ids]
  else:
   parts=[model.decode([i],skip_special_tokens=False) for i in ids]
 if decoded!=text or "".join(parts)!=text or len(ids)!=len(parts) or \
    not ids or any(not p or not p.isascii() for p in parts):
  raise ValueError("Original native per-token byte reconstruction invalid")
 if any(int(i) not in src["ordinary_ids"] for i in ids):
  raise ValueError("Source control/unknown emitted in ordinary research text")
 return [p.encode("ascii") for p in parts]

def group_split():
 if sha(previous.PANEL/"PANEL_MANIFEST_V2.json")!=previous.PANEL_PIN:
  raise ValueError("Original research panel manifest SHA drift")
 all_rows=previous.rows(previous.PANEL/"design.jsonl",previous.SOURCE_PIN["design"],"design")
 if len(all_rows)!=22830:raise ValueError("Original source count changed")
 train,tune=previous.split_design(all_rows)
 if (len(train),len(tune))!=(20499,2331):
  raise ValueError("Previously frozen group split changed")
 return train,tune

def sample_native(train,src,name):
 samples=[]
 n=Counter()
 for row in train:
  doc_hash=row["source_doc_hash"]
  if int(hashlib.sha256(doc_hash.encode("utf8")).hexdigest()[:16],16)%SOURCE_SAMPLE_DENOM!=0:
   continue
  n["selected_design_train_docs"]+=1
  try:
   parts=native_pieces(src,row["text"])
  except ValueError as exc:
   n["ineligible_exact_source_docs"]+=1
   n["reason_"+str(exc)]+=1
   continue
  if len(parts)>SAMPLE_CAP:
   indices=sorted(random.Random(int(doc_hash[:16],16)).sample(range(len(parts)),SAMPLE_CAP))
   parts=[parts[i] for i in indices]
  rep=max(1,round(2*WEIGHTS[name][row["source_dataset"]]))
  samples.append((tuple(p.decode("ascii") for p in parts),rep))
  n["selected_native_piece_occurrences"]+=len(parts)
  n["replicated_native_piece_examples"]+=len(parts)*rep
  n["selected_source_docs_by_family_"+row["source_dataset"]]+=1
 if n["selected_design_train_docs"]<3000 or n["replicated_native_piece_examples"]<200000:
  raise ValueError("Underpopulated native teacher training-piece sample: "+json.dumps(dict(n),sort_keys=True))
 if n["ineligible_exact_source_docs"]>.05*n["selected_design_train_docs"]:
  raise ValueError("Too many native source docs cannot be reconstructed")
 return samples,dict(n)

def candidate_train(samples,regex):
 tok=Tokenizer(models.BPE(unk_token=None))
 tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=regex)
 tok.decoder=decoders.ByteLevel()
 teacher=trainers.BpeTrainer(vocab_size=16384,min_frequency=2,
   initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
   special_tokens=[native.EOS,native.PAD],show_progress=False)
 def strings():
  for pieces,rep in samples:
   for part in pieces:
    for _ in range(rep):
     yield part
 tok.train_from_iterator(strings(),trainer=teacher)
 doc=json.loads(tok.to_str())
 vocab=set(doc["model"]["vocab"])-{native.EOS,native.PAD}
 native.validate_child(doc,doc["model"]["merges"],vocab)
 if doc.get("normalizer") is not None or \
    doc["model"]["vocab"][native.EOS]!=0 or doc["model"]["vocab"][native.PAD]!=1 or \
    len(doc["model"]["merges"])!=16126 or tok.get_vocab_size(with_added_tokens=True)!=16384:
  raise ValueError("New student 16K/EOS/PAD/raw-ASCII contract violated")
 for text in ("abc def 123","\n \r\tA", "é e\u0301","北京","🌱","A\x00B",
              "def foo(x):\n return 7", "😀 emoji"):
  native.encode_exact(tok,doc,text)
 return tok,doc

def endpos(parts):
 out=set()
 cur=0
 for p in parts:
  cur+=len(p)
  out.add(cur)
 return out

def score_student(src,tok,doc,rows,historical):
 ultra_tok,ultra_doc=historical
 counts=Counter()
 for row in rows:
  t=row["text"]
  try:
   teacher=native_pieces(src,t)
  except ValueError:
   counts["excluded_native_docs"]+=1
   continue
  student=native.encode_exact(tok,doc,t)
  old=native.encode_exact(ultra_tok,ultra_doc,t)
  if b"".join(student)!=t.encode("ascii") or \
     b"".join(old)!=t.encode("ascii"):
   raise ValueError("Student/historical source byte reconstruction diverged")
  tb=endpos(teacher)
  sb=endpos(student)
  ob=endpos(old)
  counts["docs"]+=1
  counts["raw_ascii_bytes"]+=len(t.encode("ascii"))
  counts["teacher_native_tokens"]+=len(teacher)
  counts["selected_student_tokens"]+=len(student)
  counts["ultra_historical_tokens"]+=len(old)
  counts["student_teacher_aligned_endpoints"]+=len(sb&tb)
  counts["ultra_teacher_aligned_endpoints"]+=len(ob&tb)
  counts["student_fewer_than_teacher_docs"]+=int(len(student)<len(teacher))
  counts["student_more_than_teacher_docs"]+=int(len(student)>len(teacher))
  # Conditional refinement: run student BPE separately within each actual
  # native source token. This guarantees N_refined>=N_teacher at accepted texts,
  # but requires native tokenizer as runtime front-end on an N64.
  refined_len=0
  for native_part in teacher:
   st=tok.encode(native_part.decode("ascii"),add_special_tokens=False)
   if not st.ids or tok.decode(st.ids,skip_special_tokens=False)!=native_part.decode("ascii"):
    raise ValueError("Teacher-boundary refinement cannot preserve raw bytes")
   refined_len+=len(st.ids)
  if refined_len<len(teacher):raise ValueError("Refinement monotonic contract failed")
  counts["refined_student_tokens"]+=refined_len
  counts["refined_less_than_teacher_docs"]+=int(refined_len<len(teacher))
 if counts["docs"]<len(rows)*.95:
  raise ValueError("Native student scoring cohort too few eligible docs")
 if counts["selected_student_tokens"]<=0 or counts["teacher_native_tokens"]<=0:
  raise ValueError("Empty native scoring")
 c=counts
 out={
  "source_docs":len(rows),"scored_docs":c["docs"],
  "source_ascii_bytes":c["raw_ascii_bytes"],
  "teacher_native_tokens":c["teacher_native_tokens"],
  "student_tokens":c["selected_student_tokens"],
  "historical_Ultra_tokens":c["ultra_historical_tokens"],
  "C_s":c["student_teacher_aligned_endpoints"]/c["selected_student_tokens"],
  "C_t":c["student_teacher_aligned_endpoints"]/c["teacher_native_tokens"],
  "C_s_historical_Ultra":c["ultra_teacher_aligned_endpoints"]/c["ultra_historical_tokens"],
  "student_to_teacher_token_ratio":c["selected_student_tokens"]/c["teacher_native_tokens"],
  "teacher_refined_student_to_teacher_token_ratio":c["refined_student_tokens"]/c["teacher_native_tokens"],
  "refined_student_token_cost_vs_standalone":c["refined_student_tokens"]/c["selected_student_tokens"],
  "student_fewer_than_teacher_docs":c["student_fewer_than_teacher_docs"],
  "student_fewer_than_teacher_rate":c["student_fewer_than_teacher_docs"]/c["docs"],
  "student_more_than_teacher_docs":c["student_more_than_teacher_docs"],
  "teacher_refined_student_fewer_than_teacher_docs":c["refined_less_than_teacher_docs"],
  "compression_ratio_vs_historical":c["ultra_historical_tokens"]/c["selected_student_tokens"],
  "native_excluded_docs":c["excluded_native_docs"],
 }
 out["design_score"]=out["C_s"]+.25*(out["compression_ratio_vs_historical"]-1)
 return out

def main():
 if OUT.exists():raise FileExistsError("Original private optimized student output is create-only")
 if sha(HERE/"SOURCE_PROBE.json")!=PROBE_PIN:
  raise ValueError("Native source probe changed after preregistration")
 train,tune=group_split()
 if sha(previous.ULTRA[0])!=previous.ULTRA[1]:
  raise ValueError("Historical student comparison SHA changed")
 historical=(Tokenizer.from_file(str(previous.ULTRA[0])),
   json.loads(previous.ULTRA[0].read_text(encoding="utf8")))
 frozen_plan_sha=sha(HERE/"PLAN.md")
 picked={}
 started=time.monotonic()
 candidates={}
 for name in NAME_MAP:
  src=load_source(name)
  samples,n=sample_native(train,src,name)
  comparison={}
  winner=None
  for profile,regex in PROFILE_REGEX.items():
   tok,doc=candidate_train(samples,regex)
   scored=score_student(src,tok,doc,tune,historical)
   comparison[profile]=scored
   key=(scored["design_score"],scored["C_s"],
     scored["compression_ratio_vs_historical"],-list(PROFILE_REGEX).index(profile))
   if winner is None or key>winner[0]:
    winner=(key,profile,tok,doc)
   print("DESIGN_TUNE",json.dumps({"teacher":name,"profile":profile,
     "C_s":round(scored["C_s"],6),
     "design_score":round(scored["design_score"],6),
     "student_to_teacher_token_ratio":round(scored["student_to_teacher_token_ratio"],4),
     "student_fewer_than_teacher_docs":scored["student_fewer_than_teacher_docs"]},
      sort_keys=True),flush=True)
  _,profile,tok,doc=winner
  picked[name]={"profile":profile,"student":tok,"doc":doc,"source":src,
                "source_sha":src["file_sha256"],"source_counts":n,
                "design_compare":comparison}
  del samples
  print("STUDENT_SELECTED",json.dumps({"teacher":name,"profile":profile,
       "elapsed_seconds":round(time.monotonic()-started,1)},sort_keys=True),flush=True)
 # Reused diagnostics only AFTER all three independent design decisions frozen.
 diagnostics={
   "legacy_713":previous.rows(previous.LEGACY[0],previous.LEGACY[1],"legacy_713"),
   "webdomain_diagnostic":previous.rows(previous.PANEL/"webdomain_diagnostic.jsonl",
                                      previous.SOURCE_PIN["webdomain_diagnostic"],"webdomain_diagnostic"),
   "wikipedia_diagnostic":previous.rows(previous.PANEL/"wikipedia_diagnostic.jsonl",
                                      previous.SOURCE_PIN["wikipedia_diagnostic"],"wikipedia_diagnostic")
 }
 results={}
 for name,w in picked.items():
  observed={label:score_student(w["source"],w["student"],w["doc"],rows,historical)
            for label,rows in diagnostics.items()}
  results[name]={
    "chosen_profile":w["profile"],
    "source_native_tokenizer_sha256":w["source_sha"],
    "source_native_piece_training":w["source_counts"],
    "two_design_tune_profiles":w["design_compare"],
    "reused_exploratory_diagnostics":observed,
    "new_student_head_trained":False,
    "teacher_full_logits_scored":False,
    "source_model_weights_modified":False
  }
  print("EXPLORATORY_OBSERVATION",json.dumps({"teacher":name,
    "web_CS":round(observed["webdomain_diagnostic"]["C_s"],6),
    "wiki_CS":round(observed["wikipedia_diagnostic"]["C_s"],6),
    "web_student_teacher_ratio":round(observed["webdomain_diagnostic"]["student_to_teacher_token_ratio"],5),
    "elapsed_seconds":round(time.monotonic()-started,1)},sort_keys=True),flush=True)
 # No private outputs until all 3 fully selected and evaluated.
 oldmask=os.umask(0o077)
 try:
  OUT.mkdir(mode=0o700,parents=True,exist_ok=False)
 finally:
  os.umask(oldmask)
 pins={}
 for name,w in picked.items():
  dst=OUT/(name+"_OPTIMIZED_ASCII16K_STUDENT_UNTRAINED.tokenizer.json")
  with dst.open("x",encoding="utf-8") as f:
   json.dump(w["doc"],f,sort_keys=True,ensure_ascii=False)
   f.write("\n")
  if Tokenizer.from_file(str(dst)).get_vocab_size(with_added_tokens=True)!=16384:
   raise ValueError("Selected student's serialized vocab wrong")
  pins[name]=sha(dst)
  results[name]["student_tokenizer_sha256"]=pins[name]
 if len(set(pins.values()))!=3:
  raise ValueError("Three independent students not different")
 rec={
  "schema":"tensor64-expanded-three-new-teacher-ASCII16K-v1",
  "preregistered_plan_sha256":frozen_plan_sha,
  "native_source_probe_sha256":PROBE_PIN,
  "selected_three_student_SHA256":pins,
  "source_design_train_docs":len(train),"source_design_tune_docs":len(tune),
  "diagnostics_reused_not_fresh":True,
  "research_only_not_model_training_authorized":True,
  "real_teacher_logits_used":False,
  "student_new_embeddings_heads_trained":False,
  "GPU_used":False,
  "no_paid_inference":True,
  "original_Groot_parked_and_not_touched":True,
  "source_priors":WEIGHTS,
  "model_results":results
 }
 original=OUT/"THREE_NEW_TEACHER_STUDENTS_PRIVATE_AGGREGATE_V1.json"
 with original.open("x",encoding="utf-8") as f:
  json.dump(rec,f,sort_keys=True,indent=2);f.write("\n")
 if json.loads(original.read_text(encoding="utf-8"))!=rec:
  raise ValueError("Private aggregate readback mismatch")
 # The public/repo receipt is safe aggregate only, no private full students or source IDs.
 safe=HERE/"RESULTS.json"
 if safe.exists():
  raise FileExistsError("Versioned Git result already present; refuse overwrite")
 safe.write_text(json.dumps(rec,sort_keys=True,indent=2)+"\n",encoding="utf-8")
 print("THREE_EXPANDED_STUDENTS_OK",json.dumps({"source_aggregate_sha256":sha(original),
   "safe_aggregate_sha256":sha(safe),"student_shas":pins,
   "elapsed_seconds":round(time.monotonic()-started,1)},sort_keys=True),flush=True)

if __name__=="__main__":
 main()

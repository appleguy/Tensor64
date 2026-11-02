#!/usr/bin/env python3
"""Source-only Nemotron teacher/student one-hop reachability explanation.

This does not compute the actual teacher posterior or train a student.
All model/tokenizer/source strings and IDs remain private. Prints aggregates.
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys

from tokenizers import Tokenizer

ROOT=Path("/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/teacher_transfer_v1")
MAP_DIR=ROOT/"precision_runtime_20261102/selected_per_teacher_students_v1"
BRIDGE_DIR=ROOT/"precision_runtime_20261102/active_teacher_adapters_v1"
sys.path.insert(0,str(BRIDGE_DIR))
import build_native_bridges as native

BASE=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022")
STUDENT=BASE/"selected_per_teacher_students_v1_run01/Nemotron35_OPTIMIZED_ASCII16K_STUDENT_UNTRAINED.tokenizer.json"
MAP=BASE/"selected_teacher_native_adapters_v1_run01/Nemotron35_PRIVATE_NATIVE_HEAD_MAP_V1.json"
EXPECTED_STUDENT="e9557e6aec7aa11b2d845a3a89d03ddc3663318e7cba1426d2120a13289a503f"
EXPECTED_ZERO=313
SRC,EXPECTED_SRC,WIDTH,STOP_IDS,_=native.NATIVE["Nemotron"]

def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for data in iter(lambda:f.read(1<<20),b""):
   h.update(data)
 return h.hexdigest()

def classify(ordinary_student_bytes, source_bytes, routed_students):
 """Count true absent-prefix versus longest-match-shadowed student tokens."""
 prefixes=set()
 exact=set()
 for raw in source_bytes:
  for i in range(1,len(raw)+1):
   sid=ordinary_student_bytes.get(raw[:i])
   if sid is not None:
    prefixes.add(sid)
  sid=ordinary_student_bytes.get(raw)
  if sid is not None:
   exact.add(sid)
 all_ids=set(ordinary_student_bytes.values())
 zeros=all_ids-set(routed_students)
 return zeros,zeros & prefixes,zeros-prefixes,zeros & exact

def run():
 if sha(STUDENT)!=EXPECTED_STUDENT or sha(SRC)!=EXPECTED_SRC:
  raise RuntimeError("Source/student SHA pin changed")
 student_doc=json.loads(STUDENT.read_text(encoding="utf-8"))
 source_doc=json.loads(SRC.read_text(encoding="utf-8"))
 native_map=json.loads(MAP.read_text(encoding="utf-8"))
 if native_map["native_output_width"]!=WIDTH or native_map["optimized_student_tokenizer_sha256"]!=EXPECTED_STUDENT:
  raise RuntimeError("Native mapping identity mismatch")
 aggregate=json.loads((BASE/"selected_teacher_native_adapters_v1_run01/FOUR_SELECTED_MODEL_NATIVE_ADAPTER_AGGREGATE_V1.json").read_text(encoding="utf-8"))
 if sha(MAP)!=aggregate["model_maps"]["Nemotron35"]["private_native_head_map_SHA256"]:
  raise RuntimeError("Native map hash not equal to pinned private aggregate")
 mapping=native_map["source_output_to_student_or_residual"]
 if len(mapping)!=WIDTH:
  raise RuntimeError("Native map incomplete")
 student_bytes={}
 for piece,idx in student_doc["model"]["vocab"].items():
  if idx in (0,1):continue
  raw=native.helper.piece_bytes(piece)
  if not raw or raw in student_bytes:
   raise RuntimeError("Student raw ByteLevel ambiguity")
  student_bytes[raw]=idx
 if len(student_bytes)!=16382:
  raise RuntimeError("Ordinary student vocabulary width mismatch")
 native_controls={int(entry["id"]) for entry in source_doc.get("added_tokens",[])}
 native_ordinary=[]
 for piece,idx in source_doc["model"]["vocab"].items():
  if idx in native_controls:continue
  raw=native.helper.piece_bytes(piece)
  if raw:
   native_ordinary.append(raw)
 routed={int(i) for i in mapping if 2<=int(i)<16384}
 zeros,shadowed,multistep,exact=classify(student_bytes,native_ordinary,routed)
 if len(zeros)!=EXPECTED_ZERO or exact:
  raise RuntimeError("Nemotron first-hop classification unexpected")
 # Real tokenizer emission frequency on the *existing* small 713 train-role
 # research panel. Explains whether missing one-hop IDs are used in the
 # sample; it is neither fresh validation nor training authorization.
 if sha(native.LEGACY)!=native.LEGACY_PIN:
  raise RuntimeError("Original 713-record research panel hash mismatch")
 tok=Tokenizer.from_file(str(STUDENT))
 emitted=Counter()
 texts=0
 for line in native.LEGACY.read_text(encoding="utf-8").splitlines():
  if not line.strip():continue
  row=json.loads(line)
  if row.get("source_role")!="train" or not row["text"].isascii():
   raise RuntimeError("Source role or ASCII policy changed")
  emitted.update(tok.encode(row["text"],add_special_tokens=False).ids)
  texts+=1
 if texts!=713:
  raise RuntimeError("Legacy panel count drift")
 emitted_ordinary=sum(n for idx,n in emitted.items() if 2<=idx<16384)
 zeros_emitted=sum(emitted[i] for i in zeros)
 shadowed_emitted=sum(emitted[i] for i in shadowed)
 student_lengths={idx:len(raw) for raw,idx in student_bytes.items()}
 length_hist=Counter()
 for idx in zeros:
  n=student_lengths[idx]
  band="1-2" if n<=2 else "3-4" if n<=4 else "5-8" if n<=8 else "9-16" if n<=16 else "17+"
  length_hist[band]+=1
 result={
  "schema":"t64-nemotron-selected-student-firsthop-explanation-v1",
  "scope":"ORIGINAL_713_ASCII_RESEARCH_ONLY_CPU",
  "teacher_source":"ORIGINAL_BASE_NATIVE_TOKENIZER_PIN",
  "native_teacher_model_logits_used":False,
  "new_student_weights_trained":False,
  "student_tokenizer_sha256":EXPECTED_STUDENT,
  "teacher_native_tokenizer_sha256":EXPECTED_SRC,
  "private_native_map_sha256":sha(MAP),
  "source_native_output_width":WIDTH,
  "student_ordinary_ids":len(student_bytes),
  "student_ordinary_ids_with_no_firsthop":len(zeros),
  "no_firsthop_but_prefix_of_some_native_token":len(shadowed),
  "no_firsthop_and_not_prefix_of_any_single_native_token":len(multistep),
  "no_firsthop_exact_native_equal_byte_token_count":len(exact),
  "no_firsthop_length_bands":dict(sorted(length_hist.items())),
  "sample_research_documents":texts,
  "sample_student_ordinary_token_occurrences":emitted_ordinary,
  "sample_no_firsthop_student_token_occurrences":zeros_emitted,
  "sample_no_firsthop_unique_student_tokens_emitted":sum(1 for i in zeros if emitted[i]),
  "sample_shadowed_zero_student_occurrences":shadowed_emitted,
  "sample_no_firsthop_occurrence_percent":round(100*zeros_emitted/max(1,emitted_ordinary),6),
  "warning":"Only longest-match static map; absent first hop does NOT imply zero exact multi-token probability. Sample counts not a new independent holdout."
 }
 return result

if __name__=="__main__":
 data=run()
 output=Path(__file__).with_name("RESULTS.json")
 if output.exists():
  if json.loads(output.read_text(encoding="utf-8"))!=data:
   raise RuntimeError("Write-once aggregate changed")
 else:
  with output.open("x",encoding="utf-8") as f:
   json.dump(data,f,indent=2,sort_keys=True);f.write("\n")
 print(json.dumps(data,sort_keys=True))

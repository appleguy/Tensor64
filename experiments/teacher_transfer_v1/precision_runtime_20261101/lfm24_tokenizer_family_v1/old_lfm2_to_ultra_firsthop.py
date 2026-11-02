"""Older LFM2-24B 65,536-way teacher to Ultra16K first-hop byte map (CPU).

Preserves native EOS7, BOS1, PAD0 and all source specials as explicit
student EOS0 or residual 16384. Never maps native PAD to Ultra PAD1.
This is NOT a canonical multi-teacher-token scorer or probability audit.
"""
from __future__ import annotations
import argparse,hashlib,json,os,sys
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"ascii16k_constrained_v1"))
import run as old
SOURCE=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/lfm24_teacher_public_tokenizers_v1/LFM2_24B_OLDER.tokenizer.json")
ULTRA=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/ultra16k_native_20261030_v3/direct/tokenizer.json")
META=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/lfm24_teacher_public_tokenizers_v1/OLDER_LFM2_METADATA_V1/METADATA_RECEIPT.json")
CORPUS=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/ascii_only_diagnostics_20261101/ascii_only_train_role_713.jsonl")
PINS={SOURCE:"2221c71b5dce048a8abae62843b92bd7deec13cc153f95fa6e3327a47b79a7da",
      ULTRA:"b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98",
      META:"befd22d9680fa9d660a4f8457f31a09a19aa57fe2d105683dcadb3e2061ccc09",
      CORPUS:"d2276d79e0fc6e0222181fec86966e7370c00131e5a572d2222a5f8859b93d00"}
WIDTH=65536
STUDENT_WIDTH=16384
EOS_TEACHER=7
BOS_TEACHER=1
PAD_TEACHER=0
EOS_STUDENT=0
PAD_STUDENT=1
RESIDUAL=STUDENT_WIDTH


def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for chunk in iter(lambda:f.read(1<<20),b""):
   h.update(chunk)
 return h.hexdigest()


def make_trie(student):
 special_ids={int(x["id"]) for x in student.get("added_tokens",[])}
 assert special_ids=={0,1}
 trie={}
 student_bytes={}
 for glyph,tid in student["model"]["vocab"].items():
  if tid in special_ids:continue
  raw=old.piece_bytes(glyph)
  if raw is None or not raw:
   raise ValueError("Student is not byte-exact BPE")
  if raw in student_bytes.values():
   raise ValueError("Duplicate student decoded byte pieces")
  node=trie
  for byte in raw:
   node=node.setdefault(byte,{})
  if None in node:raise ValueError("Student emitted bytes are not unique")
  node[None]=int(tid)
  student_bytes[int(tid)]=raw
 if len(student_bytes)!=16382:
  raise ValueError("Incorrect student ordinary width")
 for byte in range(256):
  if byte not in trie or None not in trie[byte]:
   raise ValueError("No student base token for one source byte")
 return trie,student_bytes


def longest(trie,raw):
 node=trie
 best=None
 match=0
 for index,b in enumerate(raw,1):
  if b not in node:break
  node=node[b]
  if None in node:
   best=int(node[None]);match=index
 return best,match


def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--out",type=Path,required=True)
 a=ap.parse_args()
 if a.out.exists():
  raise FileExistsError("Create-only original output directory already exists")
 for path,h in PINS.items():
  if sha(path)!=h:raise ValueError("Pinned input hash mismatch: "+path.name)
 metadata=json.loads(META.read_text(encoding="utf8"))
 cfg=metadata["data"]["config.json"]
 if (cfg["output_head_vocab"]!=WIDTH or cfg["eos_token_id"]!=EOS_TEACHER
     or cfg["pad_token_id"]!=PAD_TEACHER or cfg["bos_token_id"]!=BOS_TEACHER):
  raise ValueError("Old source model-config source width/specials drift")
 source=json.loads(SOURCE.read_text(encoding="utf8"))
 student=json.loads(ULTRA.read_text(encoding="utf8"))
 source_added={int(x["id"]):x["content"] for x in source["added_tokens"]}
 model_ids=set(source["model"]["vocab"].values())
 if (len(source_added)!=509 or len(model_ids)!=64400 or min(model_ids)!=0
     or max(model_ids)!=64399 or len(set(source_added)&model_ids)!=507):
  raise ValueError("Original old-LFM model/added-token overlap changed")
 if not {EOS_TEACHER,BOS_TEACHER,PAD_TEACHER}.issubset(source_added):
  raise ValueError("Native EOS/BOS/PAD have no explicit AddedToken")
 trie,student_bytes=make_trie(student)
 projection=[RESIDUAL]*WIDTH
 counts=Counter()
 nonbyte=[]
 native_bytes={}
 for glyph,tid in source["model"]["vocab"].items():
  if tid in source_added:continue
  raw=old.piece_bytes(glyph)
  if raw is None or not raw:
   counts["ordinary_non_ByteLevel_residual"]+=1
   nonbyte.append(tid)
   continue
  target,matched=longest(trie,raw)
  if target is None or matched==0 or not raw.startswith(student_bytes[target]):
   raise ValueError("Native ordinary token cannot map to student's ByteLevel byte base")
  if target in (EOS_STUDENT,PAD_STUDENT) or not (2<=target<STUDENT_WIDTH):
   raise ValueError("Native ordinary incorrectly mapped to special")
  projection[int(tid)]=target
  counts["ordinary_exact_bytes" if matched==len(raw) else "ordinary_teacher_longer_than_student_prefix"]+=1
  native_bytes[int(tid)]=raw
 for source_id,text in source_added.items():
  if source_id>=WIDTH:raise ValueError("AddedToken ID exceeds declared head")
  if source_id==EOS_TEACHER:
   if text!="<|im_end|>":raise ValueError("Native model EOS spelling changed")
   projection[source_id]=EOS_STUDENT
   counts["native_EOS_to_student_EOS"]+=1
  else:
   projection[source_id]=RESIDUAL
   counts["other_added_special_or_pad_to_residual"]+=1
 counts["unassigned_output_head_orphans"]=len(set(range(WIDTH))-model_ids-set(source_added))
 counts["total_residual_output_ids"]=sum(x==RESIDUAL for x in projection)
 counts["ordinary_nonByteLevel_id_count"]=len(nonbyte)
 if counts["native_EOS_to_student_EOS"]!=1 or counts["other_added_special_or_pad_to_residual"]!=508:
  raise ValueError("Original source special category count changed")
 if (counts["ordinary_exact_bytes"]+counts["ordinary_teacher_longer_than_student_prefix"]+
      counts["ordinary_non_ByteLevel_residual"]+len(source_added)+counts["unassigned_output_head_orphans"]!=WIDTH):
  raise ValueError("Full native 65,536-output-head partition incomplete")
 if projection[EOS_TEACHER]!=EOS_STUDENT or projection[BOS_TEACHER]!=RESIDUAL or projection[PAD_TEACHER]!=RESIDUAL:
  raise ValueError("Source-native EOS/BOS/PAD transition wrong")
 if PAD_STUDENT in projection:
  raise ValueError("Any teacher source output maps to student's PAD1")
 inbound={i:0 for i in range(STUDENT_WIDTH)}
 for idx in projection:
  if idx<STUDENT_WIDTH:
   inbound[idx]+=1
 counts["zero_inbound_student_ordinary_ids"]=sum(inbound[i]==0 for i in range(2,STUDENT_WIDTH))
 # The 713 strict ASCII legacy records are research-only; never emit their
 # raw text, source paths per row, token IDs, or train-role content.
 texts=[json.loads(line) for line in CORPUS.read_text(encoding="utf8").splitlines() if line.strip()]
 if len(texts)!=713 or any(r.get("source_role")!="train" or not r["text"].isascii() for r in texts):
  raise ValueError("Original source role/corpus has changed")
 stok=Tokenizer.from_file(str(SOURCE))
 utok=Tokenizer.from_file(str(ULTRA))
 hits=0
 source_count=0
 for row in texts:
  s=row["text"]
  source_pieces=old.encode_exact(stok,source,s)
  target_pieces=old.encode_exact(utok,student,s)
  ids=stok.encode(s,add_special_tokens=False).ids
  if len(ids)!=len(source_pieces) or not target_pieces:
   raise ValueError("Native original encoded token count mismatched")
  for sid,raw in zip(ids,source_pieces):
   source_count+=1
   projected=projection[sid]
   if projected==RESIDUAL:
    raise ValueError("Source emitted a residual or native-special token in qualified ASCII text")
   if projected in (EOS_STUDENT,PAD_STUDENT):
    raise ValueError("Ordinary source text emitted student special")
   target_bytes=student_bytes[projected]
   if not raw.startswith(target_bytes) or raw[0]!=target_bytes[0]:
    raise ValueError("Source first-hop ByteLevel mapping failed on original text")
   hits+=int(len(raw)==len(target_bytes))
 counts["legacy_source_docs_checked"]=len(texts)
 counts["legacy_source_tokens_checked"]=source_count
 counts["legacy_source_exact_student_piece_token_occurrences"]=hits
 result={
  "schema":"tensor64-original-lfm2-24B-65536-to-ultra16384-firsthop-v1",
  "source_original_tokenizer_sha256":PINS[SOURCE],
  "student_frozen_ultra_sha256":PINS[ULTRA],
  "model_metadata_sha256":PINS[META],
  "legacy_train_role_ASCII_sha256":PINS[CORPUS],
  "source_original_output_width":WIDTH,
  "student_output_width":STUDENT_WIDTH,
  "residual_id":RESIDUAL,
  "source_native_EOS_id":EOS_TEACHER,
  "source_native_BOS_id":BOS_TEACHER,
  "source_native_PAD_id":PAD_TEACHER,
  "student_EOS_id":EOS_STUDENT,
  "student_PAD_id":PAD_STUDENT,
  "source_to_student_or_residual":projection,
  "counts":dict(counts),
  "method":"Longest student decoded ByteLevel token prefix of one teacher-native ordinary token",
  "postprocessing":"full-native-softmax required before scattering; preserve explicit residual and native EOS",
  "exact_general_case_student_BPE_likelihood":False,
  "teacher_full_logits_computed":False,
  "source_training_authorized":False,
  "GPU_used":False,
 }
 oldumask=os.umask(0o077)
 try:
  a.out.mkdir(parents=True,mode=0o700)
 finally:
  os.umask(oldumask)
 out=a.out/"OLD_LFM2_TO_ULTRA_FIRSTHOP_MAP_V1.json"
 with out.open("x",encoding="utf8") as f:
  json.dump(result,f,sort_keys=True,separators=(",",":"))
  f.write("\n")
 # Immutable aggregate-only report does not include teacher/student token IDs.
 aggregate={
  "schema":result["schema"],
  "source_original_tokenizer_sha256":PINS[SOURCE],
  "student_frozen_ultra_sha256":PINS[ULTRA],
  "source_original_output_width":WIDTH,
  "student_output_width":STUDENT_WIDTH,
  "source_EOS_id":EOS_TEACHER,
  "student_EOS_id":EOS_STUDENT,
  "student_PAD_received_native_probability":False,
  "full_model_logits_scored":False,
  "training_authorized":False,
  "GPU_used":False,
  "counts":dict(counts),
  "firsthop_mapping_sha256":sha(out),
  "limitations":[
   "First-hop approximation does not calculate canonical multi-teacher-token completion",
   "No original model checkpoint weights or logits read",
   "Only 713 train-role ASCII texts are structural validation, not independent held-out quality",
   "Explicit source PAD0/BOS1 and unknown/special residual must be retained before any KD",
  ]
 }
 summary=a.out/"OLD_LFM2_FIRSTHOP_AGGREGATE_V1.json"
 with summary.open("x",encoding="utf8") as f:
  json.dump(aggregate,f,indent=2,sort_keys=True)
  f.write("\n")
 if json.loads(out.read_text(encoding="utf8"))!=result or json.loads(summary.read_text(encoding="utf8"))!=aggregate:
  raise ValueError("Write-once mapping serialized readback mismatch")
 print("OLD_LFM2_FIRSTHOP_MAP_OK",json.dumps({
   "map_sha256":sha(out),
   "aggregate_sha256":sha(summary),
   "counts":dict(counts),
   "student_pad_mass":0,
   "firsthop_only":True,
   "model_weights_loaded":False},sort_keys=True))

if __name__=="__main__":
 main()

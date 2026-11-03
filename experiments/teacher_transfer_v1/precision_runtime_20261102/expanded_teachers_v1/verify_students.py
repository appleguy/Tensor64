#!/usr/bin/env python3
"""Independent source-byte/tokenizer shape verifier, separate from producer.

Read-only private full student BPEs, original 713 research-only ASCII source
and independently pinned original teacher source model files.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from tokenizers import Tokenizer
from collections import Counter
import sys

HERE=Path(__file__).resolve().parent
PRIVATE=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022")
NEW=PRIVATE/"teacher_expansion_20261102/selected_optimized_ascii16k_v1_run01"
OLD_PANEL=PRIVATE/"ascii_only_diagnostics_20261101/ascii_only_train_role_713.jsonl"
OLD_PIN="d2276d79e0fc6e0222181fec86966e7370c00131e5a572d2222a5f8859b93d00"
MODELS={"Mellum2","Gemma4","Xing4"}
EOS="<|endoftext|>"
# The actual literal student controls are taken from the pinned original
# existing student tool chain to avoid hardcoding a possibly wrong token glyph.
sys.path.insert(0,str(HERE.parent.parent/"precision_runtime_20261101/ascii16k_constrained_v1"))
import run as old_contract

def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):
   h.update(b)
 return h.hexdigest()

def independent_byte_inverse():
 # GPT-2 reversible byte-to-Unicode alphabet, implemented independently of
 # the original source optimizer and selected student validator.
 bs=list(range(ord("!"),ord("~")+1))+list(range(161,173))+list(range(174,256))
 cs=bs[:]
 n=0
 for b in range(256):
  if b not in bs:
   bs.append(b);cs.append(256+n);n+=1
 mapping={chr(c):b for b,c in zip(bs,cs)}
 if len(mapping)!=256 or set(mapping.values())!=set(range(256)):
  raise ValueError("ByteLevel base inverse failed")
 return mapping

def split_merge(item):
 if isinstance(item,list) and len(item)==2:return item
 if isinstance(item,str) and " " in item:return item.split(" ",1)
 raise ValueError("Invalid BPE merge representation")

def verify_one(name,pin,byte_inverse):
 file=NEW/(name+"_OPTIMIZED_ASCII16K_STUDENT_UNTRAINED.tokenizer.json")
 if sha(file)!=pin:raise ValueError("Private student BPE hash changed: "+name)
 doc=json.loads(file.read_text(encoding="utf-8"))
 vocab=doc["model"]["vocab"]
 if doc["model"]["type"]!="BPE" or len(vocab)!=16384 or set(vocab.values())!=set(range(16384)):
  raise ValueError("Not exact contiguous 16K BPE")
 if vocab.get(old_contract.EOS)!=0 or vocab.get(old_contract.PAD)!=1:
  raise ValueError("EOS/PAD0/1 changed")
 bases=set(byte_inverse)
 if len(bases)!=256 or not bases.issubset(vocab):
  raise ValueError("All 256 ByteLevel bases required")
 added={int(x["id"]):x["content"] for x in doc.get("added_tokens",[])}
 if added!={0:old_contract.EOS,1:old_contract.PAD}:
  raise ValueError("Unexpected native source control imported")
 merges=doc["model"]["merges"]
 if len(merges)!=16126:
  raise ValueError("Expected exactly 16126 student ASCII merges")
 present=set(bases)
 for m in merges:
  left,right=split_merge(m)
  term=left+right
  if left not in present or right not in present or term not in vocab or term in present:
   raise ValueError("Merge ancestry/closure/order invalid")
  raw=bytes(byte_inverse[ch] for ch in term)
  if any(v>=0x80 for v in raw):
   raise ValueError("Learned high-byte/CJK merge forbidden")
  present.add(term)
 if len(present)!=16382 or present!=set(vocab)-{old_contract.EOS,old_contract.PAD}:
  raise ValueError("BPE model vocab/merge reachability mismatch")
 tok=Tokenizer.from_file(str(file))
 for s in ("0 1\n  e", "Å é e\u0301", "東京 北京", "🙃", "A\x00B","https://x.y/z?lang=en","def f():\n return 42"):
  if tok.decode(tok.encode(s,add_special_tokens=False).ids,skip_special_tokens=False)!=s:
   raise ValueError("Unicode/ASCII byte-roundtrip failed")
 return tok,doc

def main():
 result=json.loads((HERE/"RESULTS.json").read_text(encoding="utf-8"))
 if set(result["model_results"])!=MODELS:
  raise ValueError("Not exactly 3 independent teacher-selected new students")
 pins=result["selected_three_student_SHA256"]
 if set(pins)!=MODELS or len(set(pins.values()))!=3:
  raise ValueError("Not three distinct pinned new students")
 inverse=independent_byte_inverse()
 students={name:verify_one(name,pins[name],inverse)[0] for name in MODELS}
 if sha(OLD_PANEL)!=OLD_PIN:
  raise ValueError("Original research fixture changed")
 sample=[json.loads(x) for x in OLD_PANEL.read_text(encoding="utf-8").splitlines() if x.strip()]
 if len(sample)!=713:raise ValueError("Wrong old sample count")
 # Use source native's original tokenization, with no original control injection.
 import probe_native
 verified={}
 for name in sorted(MODELS):
  source=probe_native.source_load(name)
  counts=Counter()
  for row in sample:
   t=row["text"]
   if row.get("source_role")!="train" or not t.isascii():
    raise ValueError("Research-only source-role invariant failed")
   ids,spans,decoded=probe_native.encode(source,t)
   if decoded!=t:
    raise ValueError("Native source text roundtrip failed")
   if name=="Xing4":
    # Original SentencePiece BPE can emit native control/user-defined
    # boundaries that the independent source-piece training deliberately
    # excludes. Reimplement eligibility without calling producer code.
    from sentencepiece import sentencepiece_model_pb2 as pb
    sp=source["instance"]
    imm=sp.encode_as_immutable_proto(t)
    parts=[t[p.begin:p.end] for p in imm.pieces]
    allowed={pb.ModelProto.SentencePiece.NORMAL,
             pb.ModelProto.SentencePiece.BYTE,
             pb.ModelProto.SentencePiece.USER_DEFINED}
    model_proto=pb.ModelProto()
    from pathlib import Path
    model_proto.ParseFromString((PRIVATE/"teacher_expansion_20261102/Xing4.0-29B-A4B/tokenizer.model").read_bytes())
    if (not parts or any(not part or not part.isascii() for part in parts)
        or "".join(parts)!=t
        or any(model_proto.pieces[int(p.id)].type not in allowed for p in imm.pieces)):
     counts["excluded_native_docs"]+=1
     continue
   tok=students[name]
   stu=tok.encode(t,add_special_tokens=False)
   if tok.decode(stu.ids,skip_special_tokens=False)!=t:
    raise ValueError("New student text reconstruction failed")
   counts["docs"]+=1
   counts["native_tokens"]+=len(ids)
   counts["student_tokens"]+=len(stu.ids)
   counts["student_fewer_docs"]+=int(len(stu.ids)<len(ids))
  ref=result["model_results"][name]["reused_exploratory_diagnostics"]["legacy_713"]
  if counts["native_tokens"]!=ref["teacher_native_tokens"] or \
     counts["student_tokens"]!=ref["student_tokens"] or \
     counts["student_fewer_docs"]!=ref["student_fewer_than_teacher_docs"]:
   raise ValueError("Independent native/student counts differ from aggregate: "+name)
  verified[name]=dict(counts)
  print("INDEPENDENT_TOKENIZER_OK",json.dumps({"name":name,**counts},sort_keys=True))
 if not (result["research_only_not_model_training_authorized"] and
         result["diagnostics_reused_not_fresh"] and
         not result["student_new_embeddings_heads_trained"] and
         not result["real_teacher_logits_used"]):
  raise ValueError("Research role or model-quality evidence was silently promoted")
 print("THREE_NEW_ASCII16K_STUDENTS_INDEPENDENT_OK",json.dumps({
   "models":sorted(MODELS),"safe_result_sha256":sha(HERE/"RESULTS.json"),
   "selected_original_student_SHA256":pins,
   "private_full_student_jsons_not_committed":True},sort_keys=True))

if __name__=="__main__":
 main()

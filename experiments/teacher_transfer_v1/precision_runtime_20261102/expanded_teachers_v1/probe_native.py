#!/usr/bin/env python3
"""Private original native-tokenizer identity and bounded ASCII-panel audit.

Uses Hugging Face fast tokenizers for Mellum/Gemma, SentencePiece binary API
for Xing. Never imports or executes untrusted custom remote tokenizer Python.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from collections import Counter
from tokenizers import Tokenizer

BASE=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022")
SRC=BASE/"teacher_expansion_20261102"
PANEL=BASE/"ascii_only_diagnostics_20261101/ascii_only_train_role_713.jsonl"
PANEL_PIN="d2276d79e0fc6e0222181fec86966e7370c00131e5a572d2222a5f8859b93d00"
FILES={
 "Mellum2":"Mellum2-12B-A2.5B-Instruct/tokenizer.json",
 "Gemma4":"gemma-4-26B-A4B/tokenizer.json",
 "Xing4":"Xing4.0-29B-A4B/tokenizer.model"
}
def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as file:
  for b in iter(lambda:file.read(1<<20),b""):h.update(b)
 return h.hexdigest()

def encode(source,text):
 if source["kind"]=="spm":
  model=source["instance"]
  imm=model.encode_as_immutable_proto(text)
  ids=[p.id for p in imm.pieces]
  spans=[(int(p.begin),int(p.end)) for p in imm.pieces]
  reconstructed=model.decode(ids)
 else:
  model=source["instance"]
  enc=model.encode(text,add_special_tokens=False)
  ids=list(enc.ids)
  spans=list(enc.offsets)
  reconstructed=model.decode(ids,skip_special_tokens=False)
 return ids,spans,reconstructed

def source_load(name):
 path=SRC/FILES[name]
 if name=="Xing4":
  import sentencepiece as spm
  from sentencepiece import sentencepiece_model_pb2 as proto
  model=spm.SentencePieceProcessor(model_file=str(path))
  spec=proto.ModelProto()
  spec.ParseFromString(path.read_bytes())
  toks=spec.pieces
  counts=Counter()
  for piece in toks:
   typ=proto.ModelProto.SentencePiece.Type.Name(piece.type)
   counts["piece_type_"+typ]+=1
   if typ!="NORMAL":continue
   normalized=piece.piece.replace("▁"," ")
   if normalized.isascii() and len(normalized)>1:
    counts["ascii_ordinary_multi_pieces"]+=1
  return {
   "name":name,"kind":"spm","instance":model,
   "source_sha256":sha(path),
   "source_vocab_size":model.get_piece_size(),
   "sentencepiece_type":proto.TrainerSpec.ModelType.Name(spec.trainer_spec.model_type),
   "spm_normalizer":{"name":spec.normalizer_spec.name,"add_dummy_prefix":spec.normalizer_spec.add_dummy_prefix,
     "remove_extra_whitespaces":spec.normalizer_spec.remove_extra_whitespaces,
     "escape_whitespaces":spec.normalizer_spec.escape_whitespaces},
   "model_counts":dict(counts),
   "specials":{"bos":model.bos_id(),"eos":model.eos_id(),"pad":model.pad_id(),"unk":model.unk_id()},
  }
 doc=json.loads(path.read_text(encoding="utf-8"))
 tok=Tokenizer.from_file(str(path))
 specials={int(x["id"]) for x in doc.get("added_tokens",[]) if x.get("special")}
 typ=doc["model"]["type"]
 if typ!="BPE":raise RuntimeError("Unsupported native model type")
 raw_ascii=0
 fallback_count=0
 first_char={}
 for idx in range(tok.get_vocab_size(with_added_tokens=True)):
  if idx in specials:continue
  val=tok.decode([idx],skip_special_tokens=False)
  if val.startswith("\ufffd"):fallback_count+=1
  if val.isascii() and len(val)>1:raw_ascii+=1
 result={
  "name":name,"kind":"hf_bpe","instance":tok,
  "source_sha256":sha(path),
  "source_vocab_size":len(doc["model"]["vocab"]),
  "merges":len(doc["model"]["merges"]),
  "ascii_ordinary_multi_pieces_one_token_decode":raw_ascii,
  "single_token_lossy_decode_count":fallback_count,
  "special_count":len(specials),
  "native_normalizer":doc.get("normalizer"),
  "pretokenizer":doc.get("pre_tokenizer"),
  "decoder":doc.get("decoder"),
 }
 return result

def main():
 if sha(PANEL)!=PANEL_PIN:raise RuntimeError("Original research sample changed")
 docs=[json.loads(l) for l in PANEL.read_text().splitlines() if l.strip()]
 if len(docs)!=713 or any(r.get("source_role")!="train" or not r["text"].isascii() for r in docs):
  raise RuntimeError("Original research ASCII cohort changed")
 output={}
 for name in FILES:
  s=source_load(name)
  counts=Counter()
  token_lengths=[]
  for row in docs:
   text=row["text"]
   ids,spans,reconstructed=encode(s,text)
   if reconstructed!=text:
    counts["decoded_string_mismatch_docs"]+=1
    continue
   reconstructed_spans="".join(text[a:b] for a,b in spans if a<b)
   if reconstructed_spans!=text:
    counts["offset_span_mismatch_docs"]+=1
    if s["kind"]=="hf_bpe":
     decoded_parts="".join(s["instance"].decode([i],skip_special_tokens=False) for i in ids)
     if decoded_parts==text:
      counts["individual_token_piece_reconstructs_docs"]+=1
     else:
      continue
    else:
     continue
   if any(a>b or a<0 or b>len(text) for a,b in spans):
    counts["invalid_offsets_docs"]+=1
    continue
   counts["exact_byte_and_span_docs"]+=1
   counts["native_emitted_tokens"]+=len(ids)
   token_lengths.append(len(ids))
  s.pop("instance")
  s["sample_scope"]="ORIGINAL_713_REUSED_ASCII_RESEARCH_ONLY"
  s["source_file"]=FILES[name]
  s["cohort"]={**dict(counts),"source_docs":len(docs),
              "avg_teacher_tokens_per_exact_doc":round(sum(token_lengths)/len(token_lengths),3) if token_lengths else None}
  output[name]=s
  print("TEACHER_SOURCE_PROBE",json.dumps({"teacher":name,"source_sha256":s["source_sha256"],
    "vocab":s["source_vocab_size"],"exact_docs":counts["exact_byte_and_span_docs"],
    "decode_mismatch":counts["decoded_string_mismatch_docs"],
    "offset_mismatch":counts["offset_span_mismatch_docs"]},sort_keys=True),flush=True)
 return output

if __name__=="__main__":
 result=main()
 out=Path(__file__).with_name("SOURCE_PROBE.json")
 if out.exists() and json.loads(out.read_text())!=result:
  raise RuntimeError("Write-once probe result changed")
 if not out.exists():
  out.write_text(json.dumps(result,sort_keys=True,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
 print("SOURCE_PROBE_SHA",sha(out))

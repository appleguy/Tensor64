#!/usr/bin/env python3
"""Append-only private v2 training corpus builder from pinned JSONL documents.

Two formats per JSONL row:
  {"text":"...", "id":"..."} or
  {"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}], "id":"..."}
Source manifest lists SHA256-pinned JSONL files and families. Document-level
exact-hash dedupe and deterministic train/validation split across families.
Full-text corpus remains private, never checked into the Tensor64 repo.

Creates uint16 token and uint8 assistant-loss-mask pairs plus per-document
offsets. IMPORTANT: existing MixtureSampler ignores the masks and doc offsets;
do NOT train directly with it until the new boundary-aware sampler is admitted.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import unicodedata
from array import array
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
try:
 from transformers import PreTrainedTokenizerFast
except ImportError:  # WRX80 build venv has `tokenizers` but not `transformers`
 PreTrainedTokenizerFast=None

FAMILIES={"general","stories","instruction","technical","retro","dialogue","reasoning",
          "simplewiki","facts"}  # simplewiki/facts: knowledge_v1 plain-text families (kv1_compile.py)
class _TokenizersFallback:
 """Minimal PreTrainedTokenizerFast stand-in over `tokenizers` (same ids; eos = <|endoftext|>)."""
 def __init__(self,d:Path):
  from tokenizers import Tokenizer
  self.t=Tokenizer.from_file(str(d/"tokenizer.json"))
  self.eos_token_id=self.t.token_to_id("<|endoftext|>")
 def __len__(self):return self.t.get_vocab_size()
 def encode(self,text,add_special_tokens=False):return self.t.encode(text,add_special_tokens=add_special_tokens).ids
def _load_tokenizer(d:Path):
 if PreTrainedTokenizerFast is not None:
  try:return PreTrainedTokenizerFast.from_pretrained(str(d))
  except Exception:pass  # e.g. a bare tokenizer.json directory; ids are identical via `tokenizers`
 return _TokenizersFallback(d)
SCHEMA="t64-private-document-disjoint-corpus-v2"
def sha_file(p:Path)->str:
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
 return h.hexdigest()
def canonical(s:str)->str:
 if not isinstance(s,str):raise ValueError("text content must be str")
 return unicodedata.normalize("NFC",s.replace("\r\n","\n").replace("\r","\n")).strip()
def secondary_digest(content:str)->str:
 """Advisory NFKC/casefold/whitespace fingerprint; never replaces corpus SHA."""
 folded=" ".join(unicodedata.normalize("NFKC",content).casefold().split())
 return hashlib.sha256(folded.encode("utf8")).hexdigest()
def doc_text_spans(row:dict[str,Any])->tuple[list[tuple[str,bool]],str]:
 if "messages" in row:
  if "text" in row:raise ValueError("both text and messages supplied")
  out=[]
  for message in row["messages"]:
   role=message.get("role")
   if role not in ("user","assistant","system"):
    raise ValueError("role outside supported user/assistant/system")
   txt=canonical(message.get("content"))
   if not txt:continue
   label={"user":"User: ","assistant":"Assistant: ","system":"System: "}[role]
   out.append((label+txt+"\n",role=="assistant"))
  if not out or not any(flag for _,flag in out):
   raise ValueError("conversation record needs assistant target")
 else:
  txt=canonical(row.get("text"))
  if not txt:raise ValueError("empty document")
  out=[(txt,True)]
  # Explicitly separate free text and conversation in data inventories.
 content="".join(s for s,_ in out)
 return out,hashlib.sha256(content.encode("utf-8")).hexdigest()
def hash_to_val(h:str,val_ppm:int,salt:str)->bool:
 # Deterministic split independent of input order and duplication/ID fields.
 k=hashlib.sha256((salt+":"+h).encode()).digest()
 return int.from_bytes(k[:8],"big")%1000000 < val_ppm
def build(source_manifest:Path,tokenizer_dir:Path,out:Path,
          heldout_hashes:Path|None=None,val_ppm:int=30000,salt:str="t64-v2-1996",
          extra_manifest:dict|None=None):
 if not 1<=val_ppm<=200000:raise ValueError("val_ppm must be 1..200000")
 if not source_manifest.is_file() or source_manifest.is_symlink():raise ValueError("invalid manifest")
 if not tokenizer_dir.is_dir() or tokenizer_dir.is_symlink():raise ValueError("invalid tokenizer directory")
 if out.exists() or out.is_symlink():raise FileExistsError("output root exists: "+str(out))
 j=json.loads(source_manifest.read_text())
 if j.get("schema")!="t64-raw-document-source-list-v2":raise ValueError("invalid source manifest schema")
 entries=j.get("source_files",[])
 if not entries:raise ValueError("missing source files")
 toks=_load_tokenizer(tokenizer_dir)
 if len(toks)!=8192 or toks.eos_token_id is None:raise ValueError("expected original frozen 8192 tokenizer")
 tok_json=tokenizer_dir/"tokenizer.json"
 expected=j.get("tokenizer_sha256")
 if not expected or sha_file(tok_json)!=expected:raise ValueError("tokenizer changed")
 locked=set(); locked_secondary=set()
 if heldout_hashes:
  raw=json.loads(heldout_hashes.read_text())
  locked=set(raw.get("document_sha256",[]))
  locked_secondary=set(raw.get("normalized_text_sha256",[]))
  if not all(len(x)==64 for x in locked|locked_secondary):
   raise ValueError("invalid heldout hash list")
 # Validate every pinned file before creating any output.
 for source in entries:
  p=Path(source["path"])
  if (source.get("family") not in FAMILIES or p.is_symlink() or
      not p.is_file() or sha_file(p)!=source.get("sha256")):
   raise ValueError("missing/mutated/unsupported source: "+str(p))
 out.mkdir(mode=0o700,parents=True,exist_ok=False)
 streams={}
 spans={}
 families=sorted({src["family"] for src in entries})
 for family in families:
  for split in ("train","val"):
   data=(out/f"{split}_{family}.bin").open("xb")
   mask=(out/f"{split}_{family}.assistant_mask.bin").open("xb")
   spans[(family,split)]=(out/f"{split}_{family}.doc_spans.jsonl").open("x",encoding="utf8")
   streams[(family,split)]=(data,mask)
 counters=Counter(); tokens=Counter(); lengths=Counter(); hashes=set(); group_splits={}
 secondary_seen={}
 offset=defaultdict(int)
 try:
  for source in entries:
   family=source["family"]
   with Path(source["path"]).open("r",encoding="utf8") as f:
    for line in f:
     if not line.strip():continue
     row=json.loads(line)
     segments,h=doc_text_spans(row)
     soft=secondary_digest("".join(chunk for chunk,_ in segments))
     if h in locked:
      counters["heldout_exact_excluded"]+=1;continue
     if soft in locked_secondary:
      counters["heldout_secondary_excluded"]+=1;continue
     if h in hashes:
      counters["duplicate_exact_removed"]+=1;continue
     if soft in secondary_seen and secondary_seen[soft]!=h:
      counters["secondary_clashes_flagged"]+=1  # Flag, do not alter split.
     secondary_seen.setdefault(soft,h)
     hashes.add(h)
     group=row.get("source_group")
     if j.get("require_source_groups") and (not isinstance(group,str) or not group.strip()):
      raise ValueError("missing required source_group")
     if group is not None and (not isinstance(group,str) or not group.strip()):
      raise ValueError("invalid source_group")
     split="val" if hash_to_val(group if group is not None else h,val_ppm,salt) else "train"
     if group is not None:
      previous=group_splits.setdefault(group,split)
      if previous!=split:raise AssertionError("source group leaked across splits")
     ids=[]; mask=[]
     for chunk,assistant in segments:
      x=toks.encode(chunk,add_special_tokens=False)
      if x and any(v<0 or v>=8192 for v in x):raise ValueError("token outside frozen vocabulary")
      ids.extend(x)
      mask.extend([1 if assistant else 0]*len(x))
     if not ids:continue
     ids.append(toks.eos_token_id)
     mask.append(1)
     data,assistant_mask=streams[(family,split)]
     data.write(array("H",ids).tobytes())
     assistant_mask.write(bytes(mask))
     spans[(family,split)].write(json.dumps({"start":offset[(family,split)],
         "end":offset[(family,split)]+len(ids),"sha256":h,
         "assistant_target_tokens":sum(mask),"all_tokens":len(ids)},sort_keys=True)+"\n")
     offset[(family,split)]+=len(ids)
     counters[(family,split)]+=1
     tokens[(family,split)]+=len(ids)
     lengths["assistant_target_tokens"]+=sum(mask)
 finally:
  for a,b in streams.values():a.close();b.close()
  for a in spans.values():a.close()
 files={}
 for p in sorted(out.iterdir()):
  files[p.name]={"sha256":sha_file(p),"bytes":p.stat().st_size}
 report={"schema":SCHEMA,"source_manifest_sha256":sha_file(source_manifest),
         "tokenizer_sha256":expected,"source_files":len(entries),
         "val_ppm":val_ppm,"salt_sha256":hashlib.sha256(salt.encode()).hexdigest(),
         "newly_pinned_full_documents":len(hashes),"duplicate_exact_removed":counters["duplicate_exact_removed"],
         "locked_heldout_exact_excluded":counters["heldout_exact_excluded"],
         "locked_heldout_secondary_excluded":counters["heldout_secondary_excluded"],
         "secondary_normalized_clashes_flagged":counters["secondary_clashes_flagged"],
         "secondary_fingerprint":"NFKC_casefold_whitespace_SHA256_v1",
         "secondary_heldout_list_supplied":bool(locked_secondary),
         "secondary_heldout_screen_complete":False,  # Requires separate coverage audit.
         "docs_by_family_split":{f"{f}:{s}":counters[(f,s)] for f in families for s in ("train","val")},
         "token_counts":{f"{f}:{s}":tokens[(f,s)] for f in families for s in ("train","val")},
         "assistant_target_tokens":lengths["assistant_target_tokens"],
         "files":files,"content_exported_in_git":False,
         "near_duplicate_or_source_family_overlap_certified":False,
         "training_sampler_document_boundary_aware_ready":False,
         "source_group_split_verified":bool(j.get("require_source_groups")),
         "source_group_count":len(group_splits),
         "training_tokenizer_changed":False}
 if extra_manifest:
  clash=set(extra_manifest)&set(report)
  if clash:raise ValueError("extra manifest keys clash: "+",".join(sorted(clash)))
  report.update(extra_manifest)
 with (out/"build_manifest.json").open("x") as f:
  json.dump(report,f,sort_keys=True,indent=2);f.write("\n")
 return report
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--source-manifest",type=Path,required=True)
 p.add_argument("--tokenizer-dir",type=Path,required=True)
 p.add_argument("--out",type=Path,required=True)
 p.add_argument("--heldout-hashes",type=Path)
 p.add_argument("--val-ppm",type=int,default=30000)
 p.add_argument("--split-salt",default="t64-v2-1996")
 a=p.parse_args()
 x=build(a.source_manifest,a.tokenizer_dir,a.out,a.heldout_hashes,a.val_ppm,a.split_salt)
 print("PRIVATE_CORPUS_V2_BUILT",sum(x["token_counts"].values()),"tokens",
       x["duplicate_exact_removed"],"exact duplicates removed")
if __name__=="__main__":main()

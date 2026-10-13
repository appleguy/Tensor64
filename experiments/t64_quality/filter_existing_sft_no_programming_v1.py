#!/usr/bin/env python3
"""Native Windows CPU: quarantine programming-oriented dialogues from frozen SFT.

Outputs create-only Windows E: compiled binary/mask/doc spans. NEVER trains or
changes T: source, v8 checkpoints, or existing experiment queues.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import unicodedata
try:
 from .filter_programming_documents_v1 import assess
except ImportError:
 from filter_programming_documents_v1 import assess

def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
 return h.hexdigest()
def canonical(s):
 return unicodedata.normalize("NFC",s.replace("\r\n","\n").replace("\r","\n")).strip()
def content_spans(messages):
 out=[]
 for item in messages:
  role=item.get("role")
  if role not in ("user","assistant","system"):return None
  text=canonical(item.get("content",""))
  if not text:continue
  out.append({"user":"User: ","assistant":"Assistant: ","system":"System: "}[role]+text+"\n")
 if not out:return None
 return "".join(out)
def run(src:Path,compiled:Path,out:Path,expected_sha:str):
 if out.exists():raise FileExistsError(out)
 if sha(src)!=expected_sha:raise ValueError("source SFT JSONL mutation")
 old=json.loads((compiled/"build_manifest.json").read_text())
 if old.get("schema")!="t64-private-document-disjoint-corpus-v2":raise ValueError("unexpected compiled source schema")
 for file,meta in old["files"].items():
  p=compiled/file
  if p.stat().st_size!=meta["bytes"] or sha(p)!=meta["sha256"]:raise ValueError("old compiled source mutation")
 blocked=set();known=set();counts=Counter();samples=[]
 with src.open(encoding="utf8") as f:
  for line in f:
   row=json.loads(line)
   spans=content_spans(row["messages"])
   if spans is None:raise ValueError("malformed filtered SFT row")
   key=hashlib.sha256(spans.encode("utf8")).hexdigest()
   known.add(key)
   reason=assess(spans,{})
   counts["source_rows"]+=1
   if reason:
    blocked.add(key)
    counts["quarantined:"+reason]+=1
    if len(samples)<14:samples.append({"reason":reason,"hash":key,"excerpt":spans[:150].replace("\n"," ")})
 root=out.parent;root.mkdir(parents=True,exist_ok=True)
 out.mkdir(parents=True,mode=0o700,exist_ok=False)
 files={};spans_seen=set();total=Counter()
 for split in ("train","val"):
  name=split+"_dialogue"
  with (compiled/(name+".bin")).open("rb") as inp, (compiled/(name+".assistant_mask.bin")).open("rb") as mask_in, (compiled/(name+".doc_spans.jsonl")).open(encoding="utf8") as idx, (out/(name+".bin")).open("xb") as dst, (out/(name+".assistant_mask.bin")).open("xb") as mask_out, (out/(name+".doc_spans.jsonl")).open("x",encoding="utf8") as spans_out:
   prev=0
   for line in idx:
    item=json.loads(line)
    lo,hi=int(item["start"]),int(item["end"])
    if lo!=prev or hi<=lo:raise ValueError("invalid existing SFT spans")
    prev=hi
    h=item["sha256"]
    if h in spans_seen:raise ValueError("train/val exact duplicate")
    spans_seen.add(h)
    if h not in known:raise ValueError("SFT document missing from its pinned JSONL: "+h)
    if h in blocked:
     counts["removed_"+split]+=1
     counts["removed_tokens_"+split]+=hi-lo
     continue
    inp.seek(lo*2);mask_in.seek(lo)
    token_data=inp.read((hi-lo)*2);mask_data=mask_in.read(hi-lo)
    if len(token_data)!=(hi-lo)*2 or len(mask_data)!=(hi-lo):raise ValueError("source truncated")
    if int(item["assistant_target_tokens"])!=mask_data.count(1):
     raise ValueError("assistant mask mismatch")
    start=total[split+"_tokens"]
    dst.write(token_data);mask_out.write(mask_data)
    spans_out.write(json.dumps({"start":start,"end":start+hi-lo,"sha256":h,
     "assistant_target_tokens":mask_data.count(1),"all_tokens":hi-lo},sort_keys=True)+"\n")
    total[split+"_docs"]+=1;total[split+"_tokens"]+=hi-lo
    total["assistant_target_tokens"]+=mask_data.count(1)
   if prev!=inp.seek(0,2)//2 or prev!=mask_in.seek(0,2):
    raise ValueError("existing SFT source span coverage not complete")
 for file in sorted(out.iterdir()):
  files[file.name]={"sha256":sha(file),"bytes":file.stat().st_size}
 new={**old}
 new.update({"files":files,"token_counts":{"dialogue:train":total["train_tokens"],"dialogue:val":total["val_tokens"]},
  "docs_by_family_split":{"dialogue:train":total["train_docs"],"dialogue:val":total["val_docs"]},
  "newly_pinned_full_documents":total["train_docs"]+total["val_docs"],
  "assistant_target_tokens":total["assistant_target_tokens"],
  "programming_dialogue_quarantine":True,
  "programming_dialogues_removed":counts["removed_train"]+counts["removed_val"],
  "programming_tokens_removed":counts["removed_tokens_train"]+counts["removed_tokens_val"],
  "source_compiled_manifest_sha256":sha(compiled/"build_manifest.json"),
  "source_jsonl_sha256":expected_sha,"source_group_split_verified":bool(old.get("source_group_split_verified",False)),
  "created_utc":datetime.now(timezone.utc).isoformat()})
 (out/"build_manifest.json").write_text(json.dumps(new,sort_keys=True,indent=2)+"\n")
 report={"schema":"t64-filtered-english-assistant-sft-v1","source_jsonl_sha256":expected_sha,
  "original_document_hashes":len(known),"accepted":dict(total),
  "excluded_count":dict(counts),"examples_private":samples,
  "compiled_v2_sha256":sha(out/"build_manifest.json"),
  "source_group_split_certified":new["source_group_split_verified"],
  "heuristic_code_scrub_not_perfect":True,
  "no_training_launched":True}
 (out/"english_sft_filter_report_v1.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print("SFT_ENGLISH_FILTER_COMPLETE",json.dumps({"counts":dict(counts),"accepted":dict(total)}),flush=True)
 return report
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--source-jsonl",type=Path,required=True)
 p.add_argument("--source-sha256",required=True)
 p.add_argument("--compiled",type=Path,required=True)
 p.add_argument("--out",type=Path,required=True)
 a=p.parse_args()
 run(a.source_jsonl,a.compiled,a.out,a.source_sha256)
if __name__=="__main__":main()

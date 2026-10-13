#!/usr/bin/env python3
"""Windows CPU-only: make code-scrubbed SFT document+prompt-group train/val disjoint.

Preserves frozen 8K token IDs, existing assistant masks, original source and checkpoints.
Creates E: output once; no training, no model modification.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from filter_existing_sft_no_programming_v1 import sha,canonical,content_spans

def is_val(group:str,salt:str,ppm:int):
 b=hashlib.sha256((salt+":"+group).encode("utf8")).digest()
 return int.from_bytes(b[:8],"big")%1000000<ppm
def run(original_jsonl:Path,expected_sha:str,src:Path,out:Path,ppm:int=30000,salt:str="t64-english-facts-prompt-disjoint-v1"):
 if out.exists():raise FileExistsError(out)
 if sha(original_jsonl)!=expected_sha:raise ValueError("source JSONL SHA mismatch")
 old=json.loads((src/"build_manifest.json").read_text())
 if not old.get("programming_dialogue_quarantine"):raise ValueError("source was not code filtered")
 for name,meta in old["files"].items():
  p=src/name
  if p.stat().st_size!=meta["bytes"] or sha(p)!=meta["sha256"]:raise ValueError("source compiled file mismatch")
 groups={}; source_count=0
 with original_jsonl.open(encoding="utf8") as f:
  for line in f:
   j=json.loads(line)
   span=content_spans(j["messages"])
   if span is None:raise ValueError("malformed source dialogue")
   h=hashlib.sha256(span.encode()).hexdigest()
   first=next((canonical(x["content"]) for x in j["messages"] if x["role"]=="user" and canonical(x["content"])),"")
   if not first:raise ValueError("dialogue without user")
   group=hashlib.sha256(first.encode("utf8")).hexdigest()
   if h in groups and groups[h]!=group:raise ValueError("document group disagreement")
   groups[h]=group
   source_count+=1
 if source_count<100000:raise ValueError("unexpected small corpus")
 out.mkdir(parents=True,mode=0o700,exist_ok=False)
 counters=Counter();positions=Counter();files={}
 streams={}
 for split in ("train","val"):
  label=split+"_dialogue"
  streams[split]=((out/(label+".bin")).open("xb"),
                  (out/(label+".assistant_mask.bin")).open("xb"),
                  (out/(label+".doc_spans.jsonl")).open("x",encoding="utf8"))
 group_split={};all_docs=set()
 try:
  for original_split in ("train","val"):
   label=original_split+"_dialogue"
   with (src/(label+".bin")).open("rb") as token_file,(src/(label+".assistant_mask.bin")).open("rb") as mask_file,(src/(label+".doc_spans.jsonl")).open(encoding="utf8") as idx:
    last=0
    for ln in idx:
     item=json.loads(ln)
     lo,hi=int(item["start"]),int(item["end"]); h=item["sha256"]
     if lo!=last or hi<=lo:raise ValueError("bad original spans")
     last=hi
     if h in all_docs:raise ValueError("exact duplicate in source")
     all_docs.add(h)
     group=groups.get(h)
     if group is None:raise ValueError("document not in verified original source")
     split="val" if is_val(group,salt,ppm) else "train"
     if group in group_split and group_split[group]!=split:
      raise ValueError("same prompt-group crosses train/val")
     group_split[group]=split
     length=hi-lo
     token_file.seek(lo*2);mask_file.seek(lo)
     bits=token_file.read(length*2);mask=mask_file.read(length)
     if len(bits)!=length*2 or len(mask)!=length:raise ValueError("short input")
     targets=int(item["assistant_target_tokens"])
     if mask.count(1)!=targets:raise ValueError("assistant-only masking corruption")
     data,loss,idx_out=streams[split]
     start=positions[split]
     data.write(bits);loss.write(mask)
     idx_out.write(json.dumps({"start":start,"end":start+length,"sha256":h,
         "assistant_target_tokens":targets,"all_tokens":length},sort_keys=True)+"\n")
     positions[split]+=length
     counters[split+"_docs"]+=1
     counters[split+"_assistant_targets"]+=targets
    if last!=token_file.seek(0,2)//2 or last!=mask_file.seek(0,2):raise ValueError("source index incomplete")
 finally:
  for triple in streams.values():
   for f in triple:f.close()
 for p in sorted(out.iterdir()):
  files[p.name]={"sha256":sha(p),"bytes":p.stat().st_size}
 m={**old}
 m.update({"files":files,"token_counts":{"dialogue:train":positions["train"],"dialogue:val":positions["val"]},
  "docs_by_family_split":{"dialogue:train":counters["train_docs"],"dialogue:val":counters["val_docs"]},
  "newly_pinned_full_documents":len(all_docs),"assistant_target_tokens":counters["train_assistant_targets"]+counters["val_assistant_targets"],
  "source_group_split_verified":True,"source_group_count":len(group_split),
  "source_jsonl_sha256":expected_sha,"source_compiled_sha256":sha(src/"build_manifest.json"),
  "split_salt_sha256":hashlib.sha256(salt.encode()).hexdigest(),
  "val_ppm":ppm,"prompt_first_user_sha256_grouping":True,
  "external_test_disjointness_screened":False,
  "actual_semantic_near_duplicate_certified":False,
  "quality_gate_source":"separate exact-test screening must be independently rechecked before CUDA SFT",
  "created_utc":datetime.now(timezone.utc).isoformat()})
 (out/"build_manifest.json").write_text(json.dumps(m,indent=2,sort_keys=True)+"\n")
 print("SFT_PROMPT_DISJOINT",dict(counters),"TOKENS",dict(positions),"GROUPS",len(group_split),flush=True)
 return m
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--source-jsonl",type=Path,required=True)
 p.add_argument("--source-sha256",required=True)
 p.add_argument("--compiled",type=Path,required=True)
 p.add_argument("--out",type=Path,required=True)
 a=p.parse_args()
 run(a.source_jsonl,a.source_sha256,a.compiled,a.out)
if __name__=="__main__":main()

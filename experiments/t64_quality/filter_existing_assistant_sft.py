#!/usr/bin/env python3
"""Build a private refusal-style-scrubbed SFT corpus from pinned existing Parquet.

No generation, no persona, no edits to original source. Separate original test
split is NEVER training input. Exact response/refusal regex is heuristic, not
a trained classifier or blanket guarantee of data quality.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata
import pyarrow.parquet as pq

REFUSAL_PATTERNS=tuple(re.compile(p,re.I) for p in (
 r"\b(?:i['’]?m|i am) sorry,? but i (?:can(?:not|'t)|won't|must)\b",
 r"\bi (?:cannot|can't|won't|will not|must not) (?:assist|help|comply|provide|fulfill|engage|generate|create|answer)\b",
 r"\b(?:i'm|i am|as) an? (?:ai|artificial intelligence|large language model)\b",
 r"\bas an? (?:ai|language model|chatbot|virtual assistant)\b",
 r"\b(?:against|violate) (?:my|openai'?s|our) (?:safety )?(?:policies|policy|guidelines)\b",
 r"\bi (?:don't|do not) have (?:personal )?(?:feelings|opinions|experiences|emotions)\b",
 r"\b(?:i can'?t|i cannot) (?:help|comply) with (?:that|this) request\b",
 r"\bmy (?:programming|guidelines|policies) (?:prevent|prohibit|do not allow)\b",
))
# Existing data may carry forced-role prompts. We exclude system prompts and
# first-person AI disclaimers; specialized character/persona SFT is deferred.
BAD_SOURCE=re.compile(r"(?:jailbreak|guard|refusal|safety)",re.I)
EMAIL=re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
LONG_NUMBER=re.compile(r"\b(?:\+?\d[\d .()-]{7,}\d)\b")
def clean_text(x):
 if not isinstance(x,str):return ""
 return unicodedata.normalize("NFC",x.replace("\r\n","\n").replace("\r","\n")).strip()
def scrub(row):
 source=str(row.get("source",""))
 if BAD_SOURCE.search(source):return None,"excluded_source"
 raw=row.get("messages")
 if not isinstance(raw,list) or not raw:return None,"malformed"
 messages=[]
 for msg in raw:
  if not isinstance(msg,dict):return None,"malformed"
  role=msg.get("role");val=clean_text(msg.get("content"))
  if role=="system":return None,"system_or_role_persona"
  if role not in ("user","assistant"):return None,"tool_or_unknown_role"
  if not val:return None,"empty_message"
  if len(val)>12000:return None,"excessive_message"
  if role=="assistant":
   if any(p.search(val) for p in REFUSAL_PATTERNS):
    return None,"refusal_or_AI_disclaimer"
   if len(val)<16:return None,"short_assistant"
  if EMAIL.search(val) or LONG_NUMBER.search(val):
   return None,"possible_private_identifier"
  messages.append({"role":role,"content":val})
 if len(messages)<2 or not any(x["role"]=="assistant" for x in messages):
  return None,"no_assistant"
 if messages[0]["role"]!="user" or messages[-1]["role"]!="assistant":
  return None,"invalid_dialogue_boundary"
 if any(messages[i]["role"]==messages[i-1]["role"] for i in range(1,len(messages))):
  return None,"invalid_dialogue_order"
 if sum(len(x["content"]) for x in messages)>20000:return None,"excessive_conversation"
 canonical=json.dumps(messages,ensure_ascii=False,sort_keys=True,separators=(",",":"))
 digest=hashlib.sha256(canonical.encode("utf8")).hexdigest()
 return {"id":digest,"messages":messages,"source":source},None

def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for block in iter(lambda:f.read(8*1024*1024),b""):h.update(block)
 return h.hexdigest()
def run(root:Path,out:Path):
 receipt=json.loads((root/"snapshot_receipt_v1.json").read_text())
 if receipt.get("schema")!="t64-existing-assistant-dataset-revision-pin-v1":
  raise RuntimeError("source receipt missing")
 if not receipt.get("no_new_generation"):raise RuntimeError("requires preexisting records")
 for record in receipt["shards"]:
  f=root/record["path"]
  if (f.is_symlink() or not f.is_file() or f.stat().st_size!=record["bytes"]
      or sha(f)!=record["sha256"]):raise RuntimeError("immutable source checksum mismatch")
 if out.exists() or out.is_symlink():raise FileExistsError("create-only output occupied")
 out.mkdir(mode=0o700,parents=True)
 train=out/"dialogue.jsonl"
 counters=Counter()
 per_source=Counter()
 bytes_written=0
 exact_seen=set()
 # Separate source test split remains withheld and is never inserted into
 # the training data. We can exclude exact conversation hashes from train.
 for entry in receipt["shards"]:
  if entry["path"].startswith("data/test"):
   for batch in pq.ParquetFile(root/entry["path"]).iter_batches(batch_size=1000):
    for row in batch.to_pylist():
     x,reason=scrub(row)
     if x:exact_seen.add(x["id"])
     counters["original_test_records"]+=1
 with train.open("x",encoding="utf-8",newline="\n") as stream:
  for entry in receipt["shards"]:
   if not entry["path"].startswith("data/train"):continue
   for batch in pq.ParquetFile(root/entry["path"]).iter_batches(batch_size=1000):
    for row in batch.to_pylist():
     counters["raw_train_records"]+=1
     x,reason=scrub(row)
     if reason:
      counters[reason]+=1;continue
     if x["id"] in exact_seen:
      counters["duplicate_exact_train_or_test"]+=1;continue
     exact_seen.add(x["id"])
     stream.write(json.dumps(x,ensure_ascii=False,sort_keys=True)+"\n")
     per_source[x["source"]]+=1
     counters["accepted_train_records"]+=1
     counters["assistant_turns"]+=sum(z["role"]=="assistant" for z in x["messages"])
     counters["assistant_characters"]+=sum(len(z["content"]) for z in x["messages"] if z["role"]=="assistant")
     counters["assistant_utf8_bytes"]+=sum(len(z["content"].encode("utf8")) for z in x["messages"] if z["role"]=="assistant")
     counters["user_characters"]+=sum(len(z["content"]) for z in x["messages"] if z["role"]=="user")
     if counters["accepted_train_records"]%100000==0:
      print("FILTERED",counters["accepted_train_records"],"of",counters["raw_train_records"],flush=True)
 if counters["accepted_train_records"]<100000:
  raise RuntimeError("insufficient retained assistant data for persona-free SFT")
 # v2 builder accepts single family pinned source. Its own heldout 3% must be
 # deterministically assigned per document before training begins.
 manifest={"schema":"t64-raw-document-source-list-v2",
           "tokenizer_sha256":sha(Path(r"T:\z-scratch\t64q1\data_nr\tokenizer\tokenizer.json")),
           "source_files":[{"path":str(train),"sha256":sha(train),"family":"dialogue"}]}
 with (out/"source_manifest_v2.json").open("x") as f:
  json.dump(manifest,f,indent=2);f.write("\n")
 report={"schema":"t64-preexisting-SFT-refusal-filtered-v1",
  "source_revision":receipt["hf_revision"],"source_repository":receipt["repo"],
  "source_snapshot_receipt_sha256":sha(root/"snapshot_receipt_v1.json"),
  "filtered_jsonl_sha256":manifest["source_files"][0]["sha256"],
  "source_manifest_sha256":sha(out/"source_manifest_v2.json"),
  "no_persona_examples_generated":True,"no_original_persona_bin_used":True,
  "no_assistant_content_generated":True,
  "raw_training_and_test_shards_immutable":True,
  "separate_preexisting_test_split_never_train":True,
  "refusal_filter_is_heuristic_not_complete":True,
  "near_duplicate_or_PII_scrub_proven":False,
  "locked_Tensor64_eval_disjointness_not_proven":True,
  "counts":dict(counters),"accepted_by_source":dict(per_source),
  "source_manifest_path":str(out/"source_manifest_v2.json"),
  "train_jsonl":str(train)}
 with (out/"filter_report_v1.json").open("x") as f:
  json.dump(report,f,indent=2,sort_keys=True);f.write("\n")
 print("FILTER_DONE",counters["accepted_train_records"],"out of",counters["raw_train_records"],
       "refusal",counters["refusal_or_AI_disclaimer"],"report",out/"filter_report_v1.json",flush=True)
 return report
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--root",type=Path,required=True)
 p.add_argument("--out",type=Path,required=True)
 a=p.parse_args()
 run(a.root,a.out)
if __name__=="__main__":main()

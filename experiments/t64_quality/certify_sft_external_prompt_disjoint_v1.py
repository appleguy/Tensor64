#!/usr/bin/env python3
"""Windows CPU: exact-test prompt-group exclusion for filtered SFT v2.

Creates a new v3 E: compiled corpus, preserving old SFT and all checkpoints.
Test text stays private; only SHA fingerprints are consulted.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
from filter_existing_sft_no_programming_v1 import sha,canonical,content_spans

def all_user_prompt_groups(messages):
 """Exact NFC fingerprints of every nonempty user turn, not just the first."""
 prompts={canonical(m["content"]) for m in messages
          if m.get("role")=="user" and isinstance(m.get("content"),str)
          and canonical(m["content"])}
 if not prompts:raise ValueError("missing user prompt")
 return frozenset(hashlib.sha256(p.encode("utf8")).hexdigest() for p in prompts)
def run(source:Path,source_sha:str,compiled:Path,test_groups:Path,test_sha:str,out:Path):
 if out.exists():raise FileExistsError(out)
 if sha(source)!=source_sha or sha(test_groups)!=test_sha:raise ValueError("source/test fingerprint SHA mismatch")
 original=json.loads((compiled/"build_manifest.json").read_text())
 if not original.get("programming_dialogue_quarantine") or not original.get("source_group_split_verified"):
  raise ValueError("input SFT lacks code quarantine or prompt-group split certification")
 for name,record in original["files"].items():
  p=compiled/name
  if p.stat().st_size!=record["bytes"] or sha(p)!=record["sha256"]:raise ValueError("compiled SFT file mutation")
 tests=set(test_groups.read_text().splitlines())
 if len(tests)<20000:raise ValueError("external test group list too small")
 doc_group={};count=0
 with source.open(encoding="utf8") as f:
  for ln in f:
   row=json.loads(ln)
   content=content_spans(row["messages"])
   if content is None:raise ValueError("source malformed")
   digest=hashlib.sha256(content.encode("utf8")).hexdigest()
   doc_group[digest]=all_user_prompt_groups(row["messages"])
   count+=1
 if count<300000:raise ValueError("incomplete original filtered source")
 out.mkdir(mode=0o700,parents=True,exist_ok=False)
 totals=Counter();files={}
 for split in ("train","val"):
  stem=split+"_dialogue"
  with (compiled/(stem+".bin")).open("rb") as inp, (compiled/(stem+".assistant_mask.bin")).open("rb") as mask_in, (compiled/(stem+".doc_spans.jsonl")).open(encoding="utf8") as idx, (out/(stem+".bin")).open("xb") as tokens_out, (out/(stem+".assistant_mask.bin")).open("xb") as loss_out, (out/(stem+".doc_spans.jsonl")).open("x",encoding="utf8") as span_out:
   last=0;position=0
   for line in idx:
    item=json.loads(line)
    start,end=int(item["start"]),int(item["end"]);h=item["sha256"]
    if start!=last or end<=start:raise ValueError("span continuity failure")
    last=end
    group=doc_group.get(h)
    if group is None:raise ValueError("source doc hash absent")
    if not group.isdisjoint(tests):
     totals["heldout_prompt_documents_removed"]+=1
     totals["heldout_prompt_tokens_removed"]+=end-start
     continue
    inp.seek(start*2);mask_in.seek(start)
    bitdata=inp.read((end-start)*2);loss=mask_in.read(end-start)
    if len(bitdata)!=(end-start)*2 or len(loss)!=end-start:raise ValueError("source truncated")
    if loss.count(1)!=int(item["assistant_target_tokens"]):raise ValueError("role mask mismatch")
    tokens_out.write(bitdata);loss_out.write(loss)
    span_out.write(json.dumps({"start":position,"end":position+end-start,
      "sha256":h,"assistant_target_tokens":loss.count(1),"all_tokens":end-start},sort_keys=True)+"\n")
    position+=end-start
    totals[split+"_docs"]+=1
    totals[split+"_assistant_targets"]+=loss.count(1)
   if last!=inp.seek(0,2)//2 or last!=mask_in.seek(0,2):raise ValueError("source spans incomplete")
   totals[split+"_tokens"]=position
 for p in sorted(out.iterdir()):files[p.name]={"bytes":p.stat().st_size,"sha256":sha(p)}
 m={**original}
 m.update({"files":files,
  "token_counts":{"dialogue:train":totals["train_tokens"],"dialogue:val":totals["val_tokens"]},
  "docs_by_family_split":{"dialogue:train":totals["train_docs"],"dialogue:val":totals["val_docs"]},
  "newly_pinned_full_documents":totals["train_docs"]+totals["val_docs"],
  "assistant_target_tokens":totals["train_assistant_targets"]+totals["val_assistant_targets"],
  "external_test_disjointness_screened":True,
  "external_test_exact_prompt_disjoint":True,
  "external_test_all_user_turns_screened":True,
  "external_test_sha256":test_sha,
  "external_test_prompt_groups_count":len(tests),
  "external_test_prompt_documents_removed":totals["heldout_prompt_documents_removed"],
  "external_test_prompt_tokens_removed":totals["heldout_prompt_tokens_removed"],
  "source_compiled_sha256":sha(compiled/"build_manifest.json"),
  "semantic_near_dup_certified":False,
  "created_utc":datetime.now(timezone.utc).isoformat()})
 (out/"build_manifest.json").write_text(json.dumps(m,indent=2,sort_keys=True)+"\n")
 print("SFT_EXTERNAL_PROMPT_DISJOINT_CERTIFIED",dict(totals),"EXTERNAL_TEST_GROUPS",len(tests),flush=True)
 return m
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--source-jsonl",type=Path,required=True)
 p.add_argument("--source-sha256",required=True)
 p.add_argument("--compiled",type=Path,required=True)
 p.add_argument("--test-groups",type=Path,required=True)
 p.add_argument("--test-sha256",required=True)
 p.add_argument("--out",type=Path,required=True)
 a=p.parse_args()
 run(a.source_jsonl,a.source_sha256,a.compiled,a.test_groups,a.test_sha256,a.out)
if __name__=="__main__":main()

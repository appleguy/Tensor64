#!/usr/bin/env python3
"""Verified token-preserving merge of already-compiled document-bounded v2 corpora.

Useful for large corpora: avoid duplicate tokenization and enforce exact cross-source
document dedup. Keep dialogue SFT in a separate corpus, never mixed into pretraining.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from .v2_training_adapter import sha256 as hash_file, verify_compiled_v2

ALLOWED_PRETRAIN={"general","stories","reasoning"}
def merge(inputs:list[Path],out:Path,tokenizer:Path,families:set[str],
          excluded_hashes:Path|None=None):
 if len(inputs)<2:raise ValueError("expected two or more compiled inputs")
 if not families or not families.issubset(ALLOWED_PRETRAIN):
  raise ValueError("pretraining merge excludes dialogue and instruction SFT")
 if out.exists() or out.is_symlink():raise FileExistsError(str(out))
 exclusions=set(); exclusion_sha=None
 if excluded_hashes is not None:
  if not excluded_hashes.is_file() or excluded_hashes.is_symlink():
   raise ValueError("missing quarantine hash file")
  exclusion_sha=hash_file(excluded_hashes)
  receipt=excluded_hashes.with_suffix(".receipt.json")
  if not receipt.is_file() or json.loads(receipt.read_text()).get("sha256")!=exclusion_sha:
   raise ValueError("quarantine receipt missing or mismatched")
  with excluded_hashes.open() as f:
   for line in f:
    s=line.strip()
    if len(s)!=64 or any(c not in "0123456789abcdef" for c in s):
     raise ValueError("invalid excluded document SHA")
    exclusions.add(s)
  if len(exclusions)!=sum(1 for _ in excluded_hashes.open()):
   raise ValueError("duplicate quarantine SHA")
 manifests=[]
 for root in inputs:
  receipt=verify_compiled_v2(root,tokenizer)
  m=json.loads((root/"build_manifest.json").read_text())
  if not m.get("source_group_split_verified"):raise ValueError("source group split not verified")
  if m.get("source_manifest_sha256") is None:raise ValueError("source receipt missing")
  manifests.append((root,m,receipt))
 if len({m["tokenizer_sha256"] for _,m,_ in manifests})!=1:
  raise ValueError("frozen tokenizer differs")
 if len({(m["salt_sha256"],m["val_ppm"]) for _,m,_ in manifests})!=1:
  raise ValueError("incompatible group split salt or ratio")
 out.mkdir(mode=0o700,parents=True,exist_ok=False)
 counts=Counter();tokens=Counter();sha_seen=set()
 handles={}
 try:
  for family in sorted(families):
   for split in ("train","val"):
    name=f"{split}_{family}"
    bins=(out/(name+".bin")).open("xb")
    masks=(out/(name+".assistant_mask.bin")).open("xb")
    spans=(out/(name+".doc_spans.jsonl")).open("x",encoding="utf8")
    handles[(family,split)]=(bins,masks,spans)
  for root,m,receipt in manifests:
   for family in sorted(families):
    for split in ("train","val"):
     tag=f"{split}_{family}"
     tokenfile=root/(tag+".bin")
     maskfile=root/(tag+".assistant_mask.bin")
     spanfile=root/(tag+".doc_spans.jsonl")
     if not tokenfile.is_file():continue
     output_data,output_mask,output_spans=handles[(family,split)]
     last=0
     with tokenfile.open("rb") as input_data,maskfile.open("rb") as input_mask,spanfile.open(encoding="utf8") as idx:
      for ln in idx:
       j=json.loads(ln)
       first,end=int(j["start"]),int(j["end"])
       if first!=last or end<=first:raise ValueError("source spans missing or reordered")
       last=end
       sha=j["sha256"]
       if sha in exclusions:
        counts["programming_documents_removed"]+=1
        counts["programming_tokens_removed"]+=end-first
        continue
       if sha in sha_seen:
        counts["cross_source_exact_duplicates"]+=1
        continue
       length=end-first
       input_data.seek(first*2)
       input_mask.seek(first)
       data=input_data.read(length*2)
       mask=input_mask.read(length)
       if len(data)!=2*length or len(mask)!=length:raise ValueError("truncated source span")
       if mask.count(1)!=int(j["assistant_target_tokens"]):
        raise ValueError("assistant mask inconsistent with source receipt")
       sha_seen.add(sha)
       off=tokens[(family,split)]
       output_data.write(data)
       output_mask.write(mask)
       output_spans.write(json.dumps({"start":off,"end":off+length,
        "sha256":sha,"assistant_target_tokens":mask.count(1),
        "all_tokens":length},sort_keys=True)+"\n")
       tokens[(family,split)]+=length
       counts[(family,split)]+=1
       counts["assistant_target_tokens"]+=mask.count(1)
     if last!=tokenfile.stat().st_size//2 or last!=maskfile.stat().st_size:
      raise ValueError("input span index not exhaustive")
 finally:
  for triple in handles.values():
   for f in triple:f.close()
 files={}
 for p in sorted(out.iterdir()):
  files[p.name]={"bytes":p.stat().st_size,"sha256":hash_file(p)}
 salt=manifests[0][1]["salt_sha256"]
 val=manifests[0][1]["val_ppm"]
 parent=[{"root":str(root),"receipt_sha256":receipt}
         for root,_,receipt in manifests]
 m={"schema":"t64-private-document-disjoint-corpus-v2",
   "source_manifest_sha256":hashlib.sha256(json.dumps(parent,sort_keys=True).encode()).hexdigest(),
   "tokenizer_sha256":manifests[0][1]["tokenizer_sha256"],
   "source_files":sum(x["source_files"] for _,x,_ in manifests),
   "salt_sha256":salt,"val_ppm":val,
   "newly_pinned_full_documents":len(sha_seen),
   "duplicate_exact_removed":counts["cross_source_exact_duplicates"],
   "programming_document_quarantine_sha256":exclusion_sha,
   "programming_documents_removed":counts["programming_documents_removed"],
   "programming_tokens_removed":counts["programming_tokens_removed"],
   "programming_source_families_excluded":sorted({"technical","retro","instruction","dialogue"}),
   "locked_heldout_exact_excluded":sum(x.get("locked_heldout_exact_excluded",0) for _,x,_ in manifests),
   "docs_by_family_split":{f"{f}:{s}":counts[(f,s)] for f in sorted(families) for s in ("train","val")},
   "token_counts":{f"{f}:{s}":tokens[(f,s)] for f in sorted(families) for s in ("train","val")},
   "assistant_target_tokens":counts["assistant_target_tokens"],"files":files,
   "merge_receipts":parent,"merged_utc":datetime.now(timezone.utc).isoformat(),
   "source_group_split_verified":True,"source_group_count":None,
   "training_sampler_document_boundary_aware_ready":False,
   "near_duplicate_or_source_family_overlap_certified":False,
   "training_tokenizer_changed":False,"content_exported_in_git":False}
 (out/"build_manifest.json").write_text(json.dumps(m,sort_keys=True,indent=2)+"\n")
 print("MERGED_VERIFIED_DOCUMENTS",len(sha_seen),"TOKENS",sum(tokens.values()),
       "CROSS_SOURCE_EXACT_DUPLICATES",counts["cross_source_exact_duplicates"],flush=True)
 return m
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--inputs",type=Path,nargs="+",required=True)
 p.add_argument("--out",type=Path,required=True)
 p.add_argument("--tokenizer-json",type=Path,required=True)
 p.add_argument("--families",nargs="+",choices=sorted(ALLOWED_PRETRAIN),default=["general","reasoning"])
 p.add_argument("--excluded-document-sha256",type=Path,required=True,
                help="Pinned programming quarantine; fail closed if absent")
 a=p.parse_args()
 merge(a.inputs,a.out,a.tokenizer_json,set(a.families),a.excluded_document_sha256)
if __name__=="__main__":
 # Permit direct python script invocation from repo root without editable installation.
 if __package__ is None or __package__=="":
  import sys
  sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
  from experiments.t64_quality.merge_document_corpora_v2 import main as _main
  _main()
 else:main()

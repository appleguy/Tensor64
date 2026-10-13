#!/usr/bin/env python3
"""Independent receipt, mask, split, and repetition-capacity audit of compiled pretrain."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
from experiments.t64_quality.v2_training_adapter import verify_compiled_v2, sha256

def run(root:Path, tokenizer:Path, quarantine:Path, out:Path):
 if out.exists():raise FileExistsError(out)
 receipt_sha=verify_compiled_v2(root,tokenizer)
 manifest=json.loads((root/"build_manifest.json").read_text())
 if not manifest.get("programming_document_quarantine_sha256"):
  raise ValueError("programming quarantine missing")
 if sha256(quarantine)!=manifest["programming_document_quarantine_sha256"]:
  raise ValueError("programming quarantine has changed")
 excluded=set(quarantine.read_text().splitlines())
 names=set(manifest["token_counts"])
 if not names.issubset({"general:train","general:val","reasoning:train","reasoning:val"}):
  raise ValueError("unexpected training family")
 if not any(k.startswith("reasoning") for k in names):
  raise ValueError("missing factual reasoning source")
 doc_counts=Counter();lengths={};seen={};mask_counts=Counter()
 for family in ("general","reasoning"):
  for split in ("train","val"):
   label=f"{split}_{family}"
   p=root/(label+".doc_spans.jsonl")
   if not p.is_file():continue
   lens=[];last=0
   with p.open(encoding="utf8") as f:
    for line in f:
     j=json.loads(line)
     start,end=int(j["start"]),int(j["end"])
     if start!=last or end<=start:raise ValueError("broken document offsets in "+label)
     sha=j["sha256"]
     if len(sha)!=64 or sha in excluded:raise ValueError("quarantined document admitted: "+sha)
     if sha in seen:raise ValueError("train/val/source exact duplicate: "+label+" vs "+seen[sha])
     seen[sha]=label
     last=end
     lens.append(end-start)
     mask_counts[label]+=int(j["assistant_target_tokens"])
   if last!=manifest["token_counts"].get(f"{family}:{split}",0):
    raise ValueError("span coverage disagrees with frozen token count")
   if len(lens)!=manifest["docs_by_family_split"].get(f"{family}:{split}",0):
    raise ValueError("span document count mismatch")
   doc_counts[label]=len(lens)
   if lens:
    ls=sorted(lens)
    lengths[label]={"minimum":ls[0],"median":ls[len(ls)//2],
      "p90":ls[int(.9*(len(ls)-1))],"p99":ls[int(.99*(len(ls)-1))],
      "maximum":ls[-1]}
 train=sum(v for k,v in manifest["token_counts"].items() if k.endswith(":train"))
 val=sum(v for k,v in manifest["token_counts"].items() if k.endswith(":val"))
 if train<1000000000 or val<10000000:raise ValueError("insufficient English facts capacity")
 if sum(doc_counts.values())!=manifest["newly_pinned_full_documents"]:
  raise ValueError("document count differs from compiled manifest")
 if len(seen)<100000:raise ValueError("small unique document count")
 pretrain_ratio={k:round(v/max(1,train),5) for k,v in manifest["token_counts"].items()
  if k.endswith(":train")}
 exposures={
  str(steps):{family:round((steps*8192*frac)/max(1,manifest["token_counts"].get(family+":train",0)),4)
   for family,frac in (("general",.92),("reasoning",.08))}
  for steps in (20000,80000,160000)}
 report={"schema":"t64-english-facts-corpus-quality-v1",
  "manifest_sha256":receipt_sha,"quarantine_sha256":sha256(quarantine),
  "tokenizer_sha256":manifest["tokenizer_sha256"],
  "source_input_receipts":manifest.get("merge_receipts"),
  "tokens_train":train,"tokens_val":val,
  "tokens_by_family_split":manifest["token_counts"],
  "docs_by_family_split":manifest["docs_by_family_split"],
  "document_length_quantiles":lengths,
  "assistant_target_tokens_by_family_split":dict(mask_counts),
  "unique_documents":len(seen),
  "cross_source_exact_duplicate_removed":manifest["duplicate_exact_removed"],
  "programming_documents_removed":manifest["programming_documents_removed"],
  "programming_tokens_removed":manifest["programming_tokens_removed"],
  "source_exact_hash_train_val_disjoint":True,
  "all_documents_excluded_programming_hashes_absent":True,
  "near_duplicate_semantic_train_val_disjointness_proven":False,
  "programming_classification_complete_guarantee":False,
  "train_mixture_general_reasoning_target":{"general":.92,"reasoning":.08},
  "expected_exposures_by_steps_at_8192_tokens_per_step":exposures,
  "locked_persona_120_40_not_training_sources":True,
  "source_rights_status":"private_research_only_no_public_release_certification",
  "created_utc":datetime.now(timezone.utc).isoformat()}
 out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
 print("AUDIT_VERIFIED",train,"train tokens",val,"val tokens",len(seen),"docs")
 print("PROGRAMMING_REMOVED",manifest["programming_documents_removed"],manifest["programming_tokens_removed"])
 print("80K_EXPOSURES",exposures["80000"])
 return report
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--root",type=Path,required=True)
 p.add_argument("--tokenizer-json",type=Path,required=True)
 p.add_argument("--quarantine",type=Path,required=True)
 p.add_argument("--out",type=Path,required=True)
 a=p.parse_args()
 run(a.root,a.tokenizer_json,a.quarantine,a.out)
if __name__=="__main__":main()

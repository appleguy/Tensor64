#!/usr/bin/env python3
"""Opt-in conversion of independently re-screened dialogue JSONL into existing v2 corpus.

Never downloads anything, transfers to WRX80, or starts training. Private output.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

from experiments.t64_quality.build_document_disjoint_corpus_v2 import build, sha_file

FROZEN_8K_SHA="1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66"
POLICY="t64-english-conversation-no-code-no-math-v2"

def compile_approved_sample(candidate_dir:Path, qa:Path, tokenizer:Path, out:Path, heldout_hashes:Path|None=None):
 # This compiles a candidate and NEVER admits a GPU job; consent to private research
 # does not automatically certify every third-party instruction transcript.
 if out.exists():raise FileExistsError("immutable output already exists")
 receipt=json.loads(qa.read_text())
 filtered_path=candidate_dir/"filter_report.json"
 filtered=json.loads(filtered_path.read_text())
 if (receipt.get("schema")!="tensor64-independent-clean-sft-qa-v1"
     or receipt.get("policy")!=POLICY or receipt.get("sample_limit")!=0
     or receipt.get("all_accepted_rows_scanned") is not True
     or receipt.get("independent_content_rescan_passed") is not True
     or receipt.get("filter_report_sha256")!=sha_file(filtered_path)
     or filtered.get("policy")!=POLICY):
  raise ValueError("full independent clean-data QA receipt is absent or mismatched")
 dataset=candidate_dir/"train_clean_sft.jsonl"
 if sha_file(dataset)!=filtered["files"]["train"]["sha256"]:
  raise ValueError("clean training JSONL SHA mismatch")
 if sha_file(tokenizer/"tokenizer.json")!=FROZEN_8K_SHA:
  raise ValueError("not the canonical frozen 8192-token tokenizer")
 source_manifest={
  "schema":"t64-raw-document-source-list-v2",
  "tokenizer_sha256":FROZEN_8K_SHA,
  "require_source_groups":True,
  "source_files":[{
   "path":str(dataset),"sha256":sha_file(dataset),"family":"dialogue",
   "origin":"independent-English-only-SFT-filter-v2"
  }],
  "qa_receipt_sha256":sha_file(qa),
  "policy":POLICY,
 }
 source_manifest_path=out.parent/(out.name+".source_manifest.json")
 if source_manifest_path.exists():raise FileExistsError("immutable source manifest exists")
 source_manifest_path.write_text(json.dumps(source_manifest,indent=2,sort_keys=True)+"\n")
 extra={
  "english_only_no_code_screen":True,
  "math_exclusion_screen":True,
  "instruction_sft_only":True,
  "admission_rule":POLICY,
  "source_data_filter_manifest_sha256":sha_file(filtered_path),
  "independent_qa_receipt_sha256":sha_file(qa),
  "refusal_safety_persona_screen":bool(filtered.get("refusal_rule_version")),
  "locked_eval_and_factual_items_screened":bool(filtered.get("screen_script_sha256")),
  "owner_approval_for_gpu_training":False,
  "raw_source_rights_unreviewed":True,
  "locked_eval_semantic_overlap_verified":False,
  "note":"Compiled candidate, do not launch training until coordinator admission",
 }
 report=build(source_manifest_path,tokenizer,out,heldout_hashes=heldout_hashes,extra_manifest=extra)
 return {"compiled":str(out),"train_tokens":report["token_counts"].get("dialogue:train"),
         "val_tokens":report["token_counts"].get("dialogue:val"),
         "masked_assistant_target_tokens":report["assistant_target_tokens"],
         "build_manifest_sha256":sha_file(out/"build_manifest.json"),
         "private_research_only":True,"gpu_training_launched":False}
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--candidate-dir",type=Path,required=True)
 p.add_argument("--qa-receipt",type=Path,required=True)
 p.add_argument("--tokenizer-dir",type=Path,required=True)
 p.add_argument("--out",type=Path,required=True)
 p.add_argument("--heldout-hashes",type=Path)
 a=p.parse_args()
 x=compile_approved_sample(a.candidate_dir,a.qa_receipt,a.tokenizer_dir,a.out,a.heldout_hashes)
 print(json.dumps(x,indent=2,sort_keys=True))

#!/usr/bin/env python3
"""Independent fail-closed preflight for private English-only SFT candidates.

This is NOT an assurance of perfect language/topic detection. For a training
run, the pinned manifest, SHA checks, locked-eval exclusions and upstream
license restrictions must additionally be accepted by its existing coordinator.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from lingua import Language, LanguageDetectorBuilder
try:
 from . import refusal_filter as RF
except ImportError:
 import refusal_filter as RF
try:
 from .filter_english_sft import RULE_VERSION,filter_text,digest_file,messages_from_standard
except ImportError:
 from filter_english_sft import RULE_VERSION,filter_text,digest_file,messages_from_standard

LANGS="ENGLISH,SPANISH,FRENCH,GERMAN,ITALIAN,PORTUGUESE,DUTCH,RUSSIAN,UKRAINIAN,POLISH,SWEDISH,DANISH,BOKMAL,FINNISH,TURKISH,INDONESIAN,VIETNAMESE,TAGALOG,ARABIC,HINDI,CHINESE,JAPANESE,KOREAN,SWAHILI,AFRIKAANS,ALBANIAN,BASQUE,BOSNIAN,CATALAN,CROATIAN,CZECH,ESPERANTO,ESTONIAN,GREEK,HEBREW,HUNGARIAN,ICELANDIC,IRISH,LATIN,LATVIAN,LITHUANIAN,MALAY,MAORI,PERSIAN,ROMANIAN,SERBIAN,SLOVAK,SLOVENE,SOMALI,THAI,WELSH,YORUBA,ZULU".split(",")

_W={}
def _winit():
 _W["D"]=LanguageDetectorBuilder.from_languages(*(getattr(Language,x) for x in LANGS)).build()
def _wcheck(args):
 """Per-row content rescan (same rules as the sequential loop). Returns (error|None, digest, group, source)."""
 i,line,split,refusal_version=args
 D=_W["D"]
 r=json.loads(line)
 if r.get("filter_version")!=RULE_VERSION or r.get("assistant_only_loss") is not True:return ("wrong row policy",None,None,None)
 group=r.get("source_group")
 if not group or not isinstance(group,str):return ("missing group",None,None,None)
 messages=messages_from_standard(r)
 if not messages:return ("malformed messages",None,None,None)
 if refusal_version:
  rr=RF.dialogue_reasons(messages)
  if rr:return (f"refusal/safety pattern {rr[0]} {split} row {i}",None,None,None)
 combined="\n\n".join(x["content"] for x in messages)
 fail=filter_text(combined,D)
 if fail:return (f"forbidden {fail} {split} row {i}",None,None,None)
 for m in messages:
  if sum(c.isalpha() for c in m["content"])>=65:
   fail=filter_text(m["content"],D)
   if fail:return (f"forbidden turn {fail} {split} row {i}",None,None,None)
 return (None,sha256(json.dumps(messages,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),group,r["source"])

def verify_parallel(directory:Path, workers:int):
 import multiprocessing as mp
 meta=json.loads((directory/"filter_report.json").read_text())
 if meta.get("schema")!="tensor64-english-sft-admission-report-v1" or meta.get("policy")!=RULE_VERSION:raise ValueError("wrong policy")
 if meta.get("training_admission")!="candidate_only_not_certified":raise ValueError("unexpected admission state")
 rv=meta.get("refusal_rule_version")
 if rv and rv!=RF.RULE_VERSION:raise ValueError("refusal rule version mismatch")
 group_split={};digests=set();seen=Counter()
 with mp.Pool(workers,initializer=_winit) as pool:
  for split in ("train","heldout"):
   fn=meta["files"][split]["path"];path=directory/fn
   if not path.is_file() or path.is_symlink():raise ValueError("missing or symlink file")
   if digest_file(path)!=meta["files"][split]["sha256"] or path.stat().st_size!=meta["files"][split]["bytes"]:raise ValueError("SHA/size mismatch")
   def gen():
    with path.open(encoding="utf-8") as src:
     for i,line in enumerate(src):yield (i,line,split,rv)
   for err,h,group,source in pool.imap(_wcheck,gen(),chunksize=64):
    if err:raise ValueError(err)
    if group_split.setdefault(group,split)!=split:raise ValueError("source group split leakage")
    if h in digests:raise ValueError("duplicate conversation across rows")
    digests.add(h);seen[(source,split)]+=1
 return {"schema":"tensor64-independent-clean-sft-qa-v1","policy":RULE_VERSION,
         "filter_report_sha256":digest_file(directory/"filter_report.json"),
         "samples_checked":sum(seen.values()),"sample_limit":0,
         "independent_content_rescan_passed":True,"all_accepted_rows_scanned":True,
         "refusal_rescan_passed":bool(rv),
         "raw_source_rights_unreviewed":True,"semantic_near_duplicate_exclusion_unverified":True,"heldout_eval_overlap_unverified":True,
         "counts":{f"{s}:{sp}":n for (s,sp),n in sorted(seen.items())}}

def verify(directory:Path, sample_limit:int=0):
 manifest_path=directory/"filter_report.json"
 if not manifest_path.is_file() or manifest_path.is_symlink():raise ValueError("missing or symlink manifest")
 meta=json.loads(manifest_path.read_text())
 if meta.get("schema")!="tensor64-english-sft-admission-report-v1" or meta.get("policy")!=RULE_VERSION:
  raise ValueError("wrong policy")
 if meta.get("training_admission")!="candidate_only_not_certified":raise ValueError("unexpected admission state")
 D=LanguageDetectorBuilder.from_languages(*(getattr(Language,x) for x in LANGS)).build()
 group_split={}; digests=set(); seen=Counter()
 for split in ("train","heldout"):
  fn=meta["files"][split]["path"]
  if fn!=split+"_clean_sft.jsonl":raise ValueError("unexpected data filename")
  path=directory/fn
  if not path.is_file() or path.is_symlink():raise ValueError("missing or symlink file")
  if digest_file(path)!=meta["files"][split]["sha256"]:raise ValueError("SHA mismatch")
  if path.stat().st_size!=meta["files"][split]["bytes"]:raise ValueError("byte count mismatch")
  with path.open(encoding="utf-8") as src:
   for i,line in enumerate(src):
    if sample_limit and i>=sample_limit:break
    r=json.loads(line)
    if r.get("filter_version")!=RULE_VERSION or r.get("assistant_only_loss") is not True:raise ValueError("wrong row policy")
    group=r.get("source_group")
    if not group or not isinstance(group,str):raise ValueError("missing group")
    other=group_split.setdefault(group,split)
    if other!=split:raise ValueError("source group split leakage")
    messages=messages_from_standard(r)
    if not messages:raise ValueError("malformed messages")
    if meta.get("refusal_rule_version"):  # owner rule 2026-10-16: rescan EVERY accepted dialogue for refusal/safety/persona patterns
     if meta["refusal_rule_version"]!=RF.RULE_VERSION:raise ValueError("refusal rule version mismatch")
     rr=RF.dialogue_reasons(messages)
     if rr:raise ValueError(f"refusal/safety pattern {rr[0]} {split} row {i}")
    combined="\n\n".join(x["content"] for x in messages)
    fail=filter_text(combined,D)
    if fail:raise ValueError(f"forbidden {fail} {split} row {i}")
    for m in messages:
     if sum(c.isalpha() for c in m["content"])>=65:
      fail=filter_text(m["content"],D)
      if fail:raise ValueError(f"forbidden turn {fail} {split} row {i}")
    h=sha256(json.dumps(messages,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    if h in digests:raise ValueError("duplicate conversation across rows")
    digests.add(h);seen[(r["source"],split)]+=1
 return {"schema":"tensor64-independent-clean-sft-qa-v1","policy":RULE_VERSION,
         "filter_report_sha256":digest_file(manifest_path),
         "samples_checked":sum(seen.values()),"sample_limit":sample_limit,
         "independent_content_rescan_passed":True,
         "refusal_rescan_passed":bool(meta.get("refusal_rule_version")),
         "all_accepted_rows_scanned":sample_limit==0,
         "raw_source_rights_unreviewed":True,
         "semantic_near_duplicate_exclusion_unverified":True,
         "heldout_eval_overlap_unverified":True,
         "counts":{f"{s}:{sp}":n for (s,sp),n in sorted(seen.items())}}
if __name__=="__main__":
 a=argparse.ArgumentParser();a.add_argument("--candidate-dir",type=Path,required=True);a.add_argument("--sample-limit",type=int,default=0);a.add_argument("--workers",type=int,default=1);args=a.parse_args()
 report=verify_parallel(args.candidate_dir,args.workers) if args.workers>1 and not args.sample_limit else verify(args.candidate_dir,args.sample_limit);print(json.dumps(report,indent=2,sort_keys=True))

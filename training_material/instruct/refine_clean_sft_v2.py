#!/usr/bin/env python3
"""Re-screen a pinned v1 private candidate with stricter v2 rules, no raw duplication."""
from collections import Counter
import argparse
import json
from pathlib import Path
from lingua import Language, LanguageDetectorBuilder

try:
 from .filter_english_sft import RULE_VERSION, filter_text, digest_file, messages_from_standard
except ImportError:
 from filter_english_sft import RULE_VERSION, filter_text, digest_file, messages_from_standard

PREVIOUS="t64-english-conversation-no-code-no-math-v1"
LANGS="ENGLISH,SPANISH,FRENCH,GERMAN,ITALIAN,PORTUGUESE,DUTCH,RUSSIAN,UKRAINIAN,POLISH,SWEDISH,DANISH,BOKMAL,FINNISH,TURKISH,INDONESIAN,VIETNAMESE,TAGALOG,ARABIC,HINDI,CHINESE,JAPANESE,KOREAN,SWAHILI,AFRIKAANS,ALBANIAN,BASQUE,BOSNIAN,CATALAN,CROATIAN,CZECH,ESPERANTO,ESTONIAN,GREEK,HEBREW,HUNGARIAN,ICELANDIC,IRISH,LATIN,LATVIAN,LITHUANIAN,MALAY,MAORI,PERSIAN,ROMANIAN,SERBIAN,SLOVAK,SLOVENE,SOMALI,THAI,WELSH,YORUBA,ZULU".split(",")

def refine(inp:Path,out:Path):
 if out.exists():raise FileExistsError("immutable output exists")
 prev_report=inp/"filter_report.json"
 previous=json.loads(prev_report.read_text())
 if previous["policy"]!=PREVIOUS or previous["training_admission"]!="candidate_only_not_certified":
  raise ValueError("unapproved parent")
 for split in ("train","heldout"):
  m=previous["files"][split]
  p=inp/m["path"]
  if p.is_symlink() or digest_file(p)!=m["sha256"]:raise ValueError("parent SHA mismatch")
 out.mkdir(parents=True,mode=0o700)
 d=LanguageDetectorBuilder.from_languages(*(getattr(Language,x) for x in LANGS)).build()
 counts=Counter()
 for split in ("train","heldout"):
  src=inp/previous["files"][split]["path"]
  target=out/(split+"_clean_sft.jsonl")
  with src.open(encoding="utf-8") as f,target.open("x",encoding="utf-8") as w:
   for line in f:
    r=json.loads(line);counts[(r.get("source"),"examined")]+=1
    if r.get("filter_version")!=PREVIOUS:raise ValueError("incorrect parent row version")
    messages=messages_from_standard(r)
    if not messages: raise ValueError("bad parent messages")
    content="\n\n".join(m["content"] for m in messages)
    failure=filter_text(content,d)
    if failure is None:
     for m in messages:
      if sum(ch.isalpha() for ch in m["content"])>=65:
       failure=filter_text(m["content"],d)
       if failure:break
    if failure:
     counts[(r["source"],"rejected_"+failure)]+=1
     continue
    r["filter_version"]=RULE_VERSION
    w.write(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n")
    counts[(r["source"],"accepted_"+split)]+=1
 result={
  "schema":"tensor64-english-sft-admission-report-v1",
  "policy":RULE_VERSION,
  "training_admission":"candidate_only_not_certified",
  "parent_filter_report_sha256":digest_file(prev_report),
  "raw_manifest_sha256":previous["raw_manifest_sha256"],
  "hash_sample_ppm":previous.get("hash_sample_ppm"),
  "source_license_review_required":True,
  "semantic_near_dedup_certified":False,
  "code_math_language_absence_certified":False,
  "heldout_contamination_certified":False,
  "counters":{f"{s}:{r}":n for (s,r),n in sorted(counts.items())},
  "files":{s:{"path":s+"_clean_sft.jsonl","bytes":(out/(s+"_clean_sft.jsonl")).stat().st_size,
               "sha256":digest_file(out/(s+"_clean_sft.jsonl"))} for s in ("train","heldout")},
 }
 (out/"filter_report.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
 return result
if __name__=="__main__":
 a=argparse.ArgumentParser();a.add_argument("--input",type=Path,required=True);a.add_argument("--output",type=Path,required=True)
 args=a.parse_args();result=refine(args.input,args.output);print(json.dumps(result,indent=2,sort_keys=True))

#!/usr/bin/env python3
"""Conservative SFT admission: English prose only, no code/math; fail closed.

Research-only private output. A pass is *heuristic*, not a guarantee that an
unreviewed dataset has no foreign-language fragments or concealed code/math.
Never feed raw files into a trainer. Freeze this filter before matched studies.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import unicodedata

import pyarrow.parquet as pq
from lingua import Language, LanguageDetectorBuilder

RULE_VERSION = "t64-english-conversation-no-code-no-math-v2"
REGEX_CODE = [
 r"(?i)\b(?:algorithm|programming|computer program|software code|source code|write a program|write an app|coding|codebase|developer tools|game engine|unity asset|unreal engine|github|gitlab|command line|terminal command|json|yaml|xml|api endpoint|regular expression|shell commands|compiler|interpreter|debugger)\b",
 r"(?i)\b(?:print|console\.log|printf|alert|open|len|int|float|str)\s*\(",
 r"(?:==|!=|<=|>=|&&|\|\||->|:=|\b(?:if|while|for)\s*\([^)]{1,100}\)\s*\{)",
 r"(?i)(?:\\\\)?```|<\s*/?\s*(?:script|style|code|pre)\b",
 r"(?i)\b(?:python|javascript|typescript|c\+\+|c#|java programming|sql|regex|html|css|bash|shell script|programming|source code|pseudocode|write code|code snippet|coding exercise|code block|software development|debugging code|compiler)\b",
 r"(?i)\b(?:def|class|function)\s+[a-z_][\w]*\s*\(",
 r"(?i)\b(?:import\s+\w+|from\s+\w+\s+import\b|#include\s*<|SELECT\s+.+\s+FROM\b|npm\s+install|pip\s+install|git\s+(?:clone|commit|push))\b",
 r"(?m)^\s*(?:\$ |>>> |\w+@\w+:[^ ]+\$|\{\s*[\"'][\w]+[\"']\s*:)\s*",
 r"(?i)(?:\b(?:https?://|localhost:\d+)|(?:\w+\.){2,}(?:py|js|ts|cpp|java|rs|sh))",
 r"(?s)[{}]\s*;|=>\s*\{|[{}]\s*\b(?:return|const|var|let)\b",
]
REGEX_MATH = [
 r"(?i)\b(?:graph(?:s|ing)?|chart(?:s|ing)?|dataset analysis|data plot|financial calculation|geometry|algebraic|arithmetic|fractional|number theory|word problem|quantitative|count the|how many|how much (?:do|does|will|would|is|are)|numeric|numerical|sum|product of|exponents?|exponential|percent|ratio|proportion|correlation|median|mode|mean of|volume of|area of|circumference|triangle angle)\b",
 r"(?i)\b(?:math|mathematics|mathematical|arithmetic|algebra|calculus|geometry|trigonometry|probability|statistics|statistical|equation|formula|derivative|integral|polynomial|fraction|numerator|denominator|logarithm|percentages?|percentage|multiplication|division|multiply|divide|divided|quadratic|factorial|factorize|square root|variance|mean squared|prime numbers?|sum of|average of|perimeter|hypotenuse|sine|cosine|tangent)\b",
 r"(?i)\b(?:calculate|compute|solve for|simplify the|estimate the cost|how many (?:more|times)|what is the (?:total|difference|ratio)|add (?:up|these numbers)|subtract|work out the (?:answer|number))\b",
 r"(?:\d+(?:\.\d+)?\s*[+*/=×÷^]\s*\d+|[∑∫√≈≠≤≥∞∂∀∈∉²³±])",
 r"(?i)(?:\b\d+(?:\.\d+)?\s*%|\b\d+\s*(?:percent|out of)\s*\d+\b|\bx\s*=\s*\d+\b)",
]
REGEX_PII = [r"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b",r"(?<!\d)(?:\+?1[- .]?)?\(?\d{3}\)?[- .]?\d{3}[- .]?\d{4}(?!\d)"]
C = [re.compile(x) for x in REGEX_CODE]
M = [re.compile(x) for x in REGEX_MATH]
P = [re.compile(x) for x in REGEX_PII]
# A few highly recognizable non-English conversational function words, useful
# when a paragraph's dominant language is English but includes foreign spans.
FOREIGN = re.compile(r"(?i)\b(?:bonjour|merci beaucoup|comment allez-vous|hola|muchas gracias|buenos días|gracias por|qué tal|como estas|cómo estás|guten tag|danke schön|auf wiedersehen|ciao bella|buongiorno|grazie mille|não sei|obrigado pela|je suis|vous êtes|ich bin|por favor|lo siento)\b")
CROSS_SCRIPT = re.compile(r"[^\W\d_]", re.UNICODE)

def sha(b: bytes) -> str: return hashlib.sha256(b).hexdigest()

def digest_file(path: Path) -> str:
 h=hashlib.sha256()
 with path.open("rb") as f:
  for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
 return h.hexdigest()

def norm(t):
 if not isinstance(t,str):raise ValueError("non-text conversation field")
 t=unicodedata.normalize("NFC",t.replace("\r\n","\n").replace("\r","\n")).strip()
 return t

def filter_text(text: str, detector) -> str | None:
 """Return deterministic first rejection reason or None."""
 if not isinstance(text,str) or not text.strip():return "empty"
 if len(text)>18000:return "too_long"
 if any(ord(x)<32 and x not in ("\n","\t") for x in text):return "control_chars"
 if any(ord(ch)>127 and ch.isalpha() for ch in text):return "non_ascii_alpha"
 if FOREIGN.search(text):return "foreign_phrase"
 if any(rx.search(text) for rx in P):return "pii"
 if any(rx.search(text) for rx in C):return "code"
 if any(rx.search(text) for rx in M):return "math"
 # Inspect multiple paragraphs individually so an English majority cannot
 # conceal a long unrelated-language paragraph.
 spans=[p.strip() for p in re.split(r"\n\s*\n",text) if p.strip()]
 texts=[text]+[s for s in spans if sum(x.isalpha() for x in s)>=70]
 for s in texts:
  if sum(x.isalpha() for x in s)<45:continue
  vals=detector.compute_language_confidence_values(s)
  if not vals or vals[0].language!=Language.ENGLISH or vals[0].value<0.25:
   return "language_confidence"
 return None

def messages_from_standard(obj):
 msgs=obj.get("messages")
 if not isinstance(msgs,list):return None
 out=[]
 for m in msgs:
  if not isinstance(m,dict) or m.get("role") not in ("user","assistant","system"):return None
  s=norm(m.get("content"))
  if not s:return None
  out.append({"role":m["role"],"content":s})
 if len(out)<2 or not any(x["role"]=="user" for x in out) or out[-1]["role"]!="assistant":return None
 # No consecutive assistant replies, no tools or multimodal.
 prior=None
 for x in out:
  if x["role"]=="system":
   if prior is not None:return None
  else:
   if prior==x["role"]:return None
   prior=x["role"]
 return out

def candidates(source, parquet_file, split):
 if source=="dolly15k":
  with parquet_file.open(encoding="utf-8") as handle:
   for i,line in enumerate(handle):
    try:r=json.loads(line)
    except (ValueError,TypeError):continue
    inst=r.get("instruction");resp=r.get("response");ctx=r.get("context") or ""
    if not isinstance(inst,str) or not isinstance(resp,str) or not isinstance(ctx,str):continue
    prompt=inst+("\n\n"+ctx if ctx else "")
    yield str(i), str(i), [{"role":"user","content":prompt},{"role":"assistant","content":resp}],split
 elif source=="oasst1":
  pf=pq.ParquetFile(parquet_file)
  rows={}
  for b in pf.iter_batches(batch_size=4096):
   for r in b.to_pylist():
    if r.get("deleted") or r.get("review_result") is not True or r.get("lang")!="en":continue
    if r.get("role") not in ("prompter","assistant"):continue
    rows[r["message_id"]]=r
  for mid,r in rows.items():
   if r["role"]!="assistant":continue
   if r.get("rank") not in (None,0):continue
   chain=[];seen=set();cur=r
   for _ in range(7):
    if cur["message_id"] in seen:break
    seen.add(cur["message_id"])
    chain.append(cur)
    pid=cur.get("parent_id")
    if not pid:break
    cur=rows.get(pid)
    if cur is None:break
   else: continue
   chain.reverse()
   if len(chain)<2 or chain[-1]["role"]!="assistant" or chain[0].get("parent_id") is not None:continue
   msg=[{"role":"user" if x["role"]=="prompter" else "assistant","content":x.get("text")} for x in chain]
   if any(not isinstance(m["content"],str) for m in msg):continue
   root=r.get("message_tree_id") or chain[0]["message_id"]
   yield mid, str(root), msg,split
 else:
  pf=pq.ParquetFile(parquet_file)
  for batch in pf.iter_batches(batch_size=1024):
   for r in batch.to_pylist():
    msgs=messages_from_standard(r)
    if not msgs:continue
    ident=str(r.get("prompt_id") or r.get("id") or sha(json.dumps(msgs).encode())[:24])
    yield ident,ident,msgs,split

def process(raw:Path,out:Path,max_per_source:int=0,hash_sample_ppm:int=1000000):
 if not 1<=hash_sample_ppm<=1000000:raise ValueError("invalid hash sample ppm")
 if out.exists():raise FileExistsError("immutable output already exists: "+str(out))
 meta=json.loads((raw/"acquisition_manifest.json").read_text())
 if meta.get("schema")!="tensor64-instruct-raw-acquisition-v1":raise ValueError("wrong raw schema")
 # Broad adversarial language set, optimized to avoid O(75) classifier cost.
 # Unsupported or ambiguous text remains unadmitted; ASCII-only is separately required.
 languages="ENGLISH,SPANISH,FRENCH,GERMAN,ITALIAN,PORTUGUESE,DUTCH,RUSSIAN,UKRAINIAN,POLISH,SWEDISH,DANISH,BOKMAL,FINNISH,TURKISH,INDONESIAN,VIETNAMESE,TAGALOG,ARABIC,HINDI,CHINESE,JAPANESE,KOREAN,SWAHILI,AFRIKAANS,ALBANIAN,BASQUE,BOSNIAN,CATALAN,CROATIAN,CZECH,ESPERANTO,ESTONIAN,GREEK,HEBREW,HUNGARIAN,ICELANDIC,IRISH,LATIN,LATVIAN,LITHUANIAN,MALAY,MAORI,PERSIAN,ROMANIAN,SERBIAN,SLOVAK,SLOVENE,SOMALI,THAI,WELSH,YORUBA,ZULU".split(",")
 detector=LanguageDetectorBuilder.from_languages(*(getattr(Language, x) for x in languages)).with_preloaded_language_models().build()
 out.mkdir(mode=0o700,parents=True)
 rejects=Counter();accepted=Counter();samples={}; seen={}
 paths={"train":out/"train_clean_sft.jsonl","heldout":out/"heldout_clean_sft.jsonl"}
 seen_hashes=set()
 with paths["train"].open("x",encoding="utf8") as train,paths["heldout"].open("x",encoding="utf8") as held:
  for source,item in meta["sources"].items():
   if "error" in item:raise ValueError("source fetch failed: "+source)
   for rawfile in item["data_files"]:
    path=raw/source/item["revision"]/rawfile["path"]
    if path.is_symlink() or not path.is_file() or digest_file(path)!=rawfile["sha256"]:
     raise ValueError("raw source failed SHA: "+str(path))
    subset="heldout" if "/test" in rawfile["path"] or "/validation" in rawfile["path"] else "train"
    for ident,group,messages,source_split in candidates(source,path,subset):
     rejects[(source,"examined")]+=1
     if max_per_source and rejects[(source,"examined")]>max_per_source:break
     # Uniform across the entire source rather than taking category-sorted prefixes.
     if int(sha((source+":"+ident).encode())[:12],16)%1000000>=hash_sample_ppm:
      rejects[(source,"hash_sample_excluded")]+=1;continue
     if not messages or messages[-1].get("role")!="assistant":
      rejects[(source,"invalid_messages")]+=1;continue
     try:
      msg=[{"role":m["role"],"content":norm(m["content"])} for m in messages]
     except (ValueError,KeyError,TypeError):
      rejects[(source,"invalid_messages")]+=1;continue
     if len(msg)>8 or sum(len(m["content"]) for m in msg)>12000:
      rejects[(source,"too_long")]+=1;continue
     if any(m["role"] not in ("user","assistant","system") for m in msg):
      rejects[(source,"invalid_role")]+=1;continue
     content="\n\n".join(m["content"] for m in msg)
     if len(content)<90:
      rejects[(source,"too_short")]+=1;continue
     failure=filter_text(content,detector)
     if not failure:
      # Every nontrivial turn independently checked; aggregate detection alone is insufficient.
      for m in msg:
       t=m["content"]
       if sum(ch.isalpha() for ch in t)>=65:
        failure=filter_text(t,detector)
        if failure:break
     if failure:
      rejects[(source,failure)]+=1;continue
     if source=="oasst1":
      # Group by root tree; preserve its source split.
      key=source+":"+group
     else:
      # Source-group collision across identical first prompts if possible.
      first=next((m["content"] for m in msg if m["role"]=="user"),content)
      key=sha(first.lower().strip().encode())
     digest=sha(json.dumps(msg,sort_keys=True,ensure_ascii=False).encode())
     if digest in seen_hashes:
      rejects[(source,"duplicate")]+=1;continue
     seen_hashes.add(digest)
     # Never let an upstream test/validation group leak into training.
     original_split=seen.setdefault(key,source_split)
     if original_split!=source_split:
      rejects[(source,"cross_split_overlap")]+=1;continue
     # Holdout 5% of each original train collection, at prompt/root group granularity.
     spl=("heldout" if source_split=="heldout" or int(sha(key.encode())[:8],16)%20==0 else "train")
     record={"id":source+":"+ident,"source":source,"source_revision":item["revision"],
             "raw_file_sha256":rawfile["sha256"],"source_group":key,
             "messages":msg,"assistant_only_loss":True,"filter_version":RULE_VERSION}
     output=train if spl=="train" else held
     output.write(json.dumps(record,ensure_ascii=False,sort_keys=True)+"\n")
     accepted[(source,spl)]+=1
 report={"schema":"tensor64-english-sft-admission-report-v1","policy":RULE_VERSION,
         "raw_manifest_sha256":digest_file(raw/"acquisition_manifest.json"),
         "training_admission":"candidate_only_not_certified","hash_sample_ppm":hash_sample_ppm,
         "classifier":"lingua-language-detector 2.2.0, 53 adversarial languages; first-rank English required",
         "counters":{f"{s}:{r}":n for (s,r),n in sorted(rejects.items())},
         "accepted":{f"{s}:{sp}":n for (s,sp),n in sorted(accepted.items())},
         "files":{k:{"path":p.name,"sha256":digest_file(p),"bytes":p.stat().st_size} for k,p in paths.items()},
         "source_license_review_required":True,"semantic_near_dedup_certified":False,
         "code_math_language_absence_certified":False,
         "heldout_contamination_certified":False}
 (out/"filter_report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 return report

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--raw",type=Path,required=True)
 ap.add_argument("--out",type=Path,required=True)
 ap.add_argument("--max-per-source",type=int,default=0)
 ap.add_argument("--hash-sample-ppm",type=int,default=1000000)
 a=ap.parse_args()
 if a.max_per_source<0:ap.error("--max-per-source must be positive or zero")
 r=process(a.raw,a.out,a.max_per_source,a.hash_sample_ppm)
 print(json.dumps({"accepted":r["accepted"],"counters":r["counters"],"bytes":{k:x["bytes"] for k,x in r["files"].items()}},indent=2))
if __name__=="__main__":main()

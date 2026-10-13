#!/usr/bin/env python3
"""Conservative English/facts curriculum quarantine, after immutable v2 compilation.

Reads normalized private source documents and emits only SHA256 exclusions.
Does not rewrite raw artifacts or touch dialogue, personas, N64, or trainers.
The resulting blocklist must be applied during a verified token-preserving merge.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import unicodedata

ALLOWED={"cosmopedia0","fineweb_dedup0","dclm_edu0","wikipedia_en0","finemath0"}
BLOCKED_SOURCE_IDS={"python_edu0","rust_reference","gbdev_pandocs"}
TOPIC=re.compile(
 r"\b(?:programming(?:\s+languages?|\s+tutorials?)?|"
 r"software\s+development|coding\s+(?:tutorial|exercises?|lessons?)|"
 r"source\s+code|code\s+(?:snippet|sample|examples?|blocks?)|"
 r"compiler\s+(?:errors?|warnings?|flags?)|"
 r"javascript|typescript|coffeescript|golang|node\.js|"
 r"ruby\s+on\s+rails|"
 r"python\s+(?:script|code|programming|function|module|package)|"
 r"rust\s+(?:programming|language|crate|compiler)|"
 r"java\s+(?:programming|code|development)|"
 r"c\+\+|c#|objective-c|visual\s+basic|"
 r"programming\s+in\s+(?:c|java|python|rust)|"
 r"write\s+a\s+(?:python\s+)?program|"
 r"git\s+(?:repository|clone|commit)|"
 r"package\.json|"
 r"(?:npm|pip|cargo)\s+install|"
 r"stackoverflow\.com|stack\s+overflow)\b",
 re.I)
CODE=re.compile(
 r"(?:```(?:\w+)?\s*\n|"
 r"(?m:^\s*(?:from\s+[\w.]+\s+import\s+\w+|"
 r"import\s+[\w.]+|def\s+\w+\s*\(|"
 r"class\s+\w+\s*[:({]|"
 r"#include\s*[<\"]|"
 r"function\s+\w+\s*\(|"
 r"console\.log\s*\(|"
 r"public\s+static\s+void\s+main\s*\(|"
 r"SELECT\s+.+\s+FROM\s+\w+|"
 r"let\s+\w+\s*=\s*(?:require\(|\{)))|"
 r"<(?:script|style)\b)",
 re.I)
HOST=re.compile(r"(?:github|gitlab|bitbucket|stackoverflow)\.(?:com|org)",re.I)
def assess(text:str,meta:dict)->str|None:
 """Reason codes are ordered and deterministic; source-level exclusion is elsewhere."""
 if not isinstance(text,str):return "invalid_text"
 url=str(meta.get("origin_url") or "")
 if HOST.search(url):return "programming_source_host"
 if CODE.search(text):return "code_structure_or_fence"
 if TOPIC.search(text) or re.search(r"\b(?:C\+\+|C#|F#|C programming)(?:\s|$|[.,:;])",text,re.I):return "programming_topic"
 # Language-name only with explicit code/programming context.
 if re.search(r"\b(?:Python|Java|Rust|Kotlin|Ruby|PHP|Lua|Scala)\b",text):
  if re.search(r"\b(?:variable|syntax|program(?:ming)?|compile|interpreter|script|repository|library|source\s+file)\b",text,re.I):
   return "programming_language_context"
 return None
def canonical(x:str)->str:
 return unicodedata.normalize("NFC",x.replace("\r\n","\n").replace("\r","\n")).strip()
def checksum(path:Path)->str:
 h=hashlib.sha256()
 with path.open("rb") as f:
  for block in iter(lambda:f.read(8*1024*1024),b""):h.update(block)
 return h.hexdigest()
def scan(manifests:list[Path],out:Path):
 if out.exists():raise FileExistsError(out)
 entries=[];counter=Counter();examples={};seen=set()
 for manifest in manifests:
  j=json.loads(manifest.read_text())
  if j.get("schema")!="t64-quality-normalized-inventory-v3":raise ValueError("unrecognized inventory")
  for item in j["source_files"]:
   name=item["name"]
   if name in ("smoltalk_train0","ultrachat_sft0"):continue
   if name not in ALLOWED:raise ValueError("unexpected training source "+name)
   f=Path(item["path"])
   if checksum(f)!=item["sha256"]:raise ValueError("source mutated "+str(f))
   entries.append({"name":name,"source_sha256":item["sha256"],"documents":item["documents"]})
   with f.open("r",encoding="utf8") as stream:
    for line in stream:
     row=json.loads(line)
     if row.get("source_id")!=name or not isinstance(row.get("text"),str):
      raise ValueError("unexpected row kind in "+name)
     text=canonical(row["text"])
     # Exact builder hash identity for text documents, independent of metadata.
     digest=hashlib.sha256(text.encode("utf-8")).hexdigest()
     if digest in seen:
      counter[name+":already_seen"]+=1;continue
     seen.add(digest)
     reason=assess(text,row.get("provenance") or {})
     counter[name+":examined"]+=1
     if reason:
      counter[name+":excluded"]+=1
      counter["reason:"+reason]+=1
      examples.setdefault(reason,[])
      if len(examples[reason])<5:
       examples[reason].append({"source":name,"id":row.get("id"),
        "preview":text[:180].replace("\n"," ")})
      row_info=(digest,name,reason)
      yield row_info,entries,counter,examples
     else:
      counter[name+":accepted"]+=1
def run(manifests:list[Path],out:Path):
 if out.exists():raise FileExistsError(out)
 out.parent.mkdir(parents=True,exist_ok=True)
 partial=out.with_suffix(".tmp")
 if partial.exists():raise FileExistsError(partial)
 seen_block=set(); final_entries=[]; final_counts=Counter(); examples={}
 try:
  with partial.open("x",encoding="utf8") as f:
   for (digest,name,reason),entries,counts,previews in scan(manifests,out):
    if digest in seen_block:continue
    seen_block.add(digest)
    f.write(digest+"\n")
    final_entries=entries
    final_counts=counts
    examples=previews
  partial.replace(out)
 except BaseException:
  partial.unlink(missing_ok=True)
  raise
 # scan() yields only rejected rows; reconstruct full count in a separate summary from fixed inventories.
 report={"schema":"t64-programming-document-quarantine-v1",
  "sha_file":str(out),"sha256":checksum(out),"excluded_hashes":len(seen_block),
  "source_inventories":[{"path":str(x),"sha256":checksum(x)} for x in manifests],
  "source_files":final_entries,"counters":dict(final_counts),
  "examples_private_review_only":examples,
  "code_filter_heuristic_not_completeness_proof":True,
  "disallowed_entire_sources":sorted(BLOCKED_SOURCE_IDS),
  "created_utc":datetime.now(timezone.utc).isoformat()}
 receipt=out.with_suffix(".receipt.json")
 receipt.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print("PROGRAMMING_QUARANTINE_HASHES",len(seen_block),"SHA256",report["sha256"],flush=True)
 print("REASONS",json.dumps({k:v for k,v in final_counts.items() if k.startswith("reason:")},sort_keys=True),flush=True)
 return report
def main():
 a=argparse.ArgumentParser()
 a.add_argument("--inventories",nargs="+",type=Path,required=True)
 a.add_argument("--out",type=Path,required=True)
 x=a.parse_args()
 run(x.inventories,x.out)
if __name__=="__main__":main()

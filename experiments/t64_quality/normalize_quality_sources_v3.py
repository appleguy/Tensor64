#!/usr/bin/env python3
"""Streaming, immutable Ultra v3 JSONL normalization and quality audit from pinned Parquet."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlparse
import pyarrow.parquet as pq
try:
 from .acquire_quality_sources_v3 import sha256_file, SOURCES
except ImportError:
 from acquire_quality_sources_v3 import sha256_file, SOURCES

KNOWN={"smoltalk_train0":"dialogue","cosmopedia0":"general",
       "fineweb_dedup0":"general","dclm_edu0":"general",
       "wikipedia_en0":"general","finemath0":"reasoning",
       "ultrachat_sft0":"dialogue"}
SHINGLE_RE=re.compile(r"\w+",re.UNICODE)
def clean(s):
 if not isinstance(s,str):return ""
 return unicodedata.normalize("NFC",s.replace("\r\n","\n").replace("\r","\n")).strip()
def full_hash(s):return hashlib.sha256(s.encode("utf-8")).hexdigest()
def nearhash(s):
 """64-bit sampled word-shingle SimHash; a conservative screen, not near-dedup proof."""
 words=SHINGLE_RE.findall(s.lower())
 if len(words)<10:return 0
 count=min(80,max(1,len(words)-4))
 offsets=[(i*(len(words)-5))//max(1,count-1) for i in range(count)]
 bits=[0]*64
 for i in offsets:
  v=int.from_bytes(hashlib.blake2b(" ".join(words[i:i+5]).encode(),digest_size=8).digest(),"big")
  for k in range(64):bits[k]+=1 if v & (1<<k) else -1
 return sum(1<<k for k,b in enumerate(bits) if b>=0)
def is_junk(s):
 if len(s)<300 or len(s)>110000:return True
 if sum(ch.isalpha() for ch in s)/max(len(s),1)<0.42:return True
 if len(set(s.lower().split()))<35:return True
 if s.count("\n")>len(s)//7:return True
 return False
def prepare(name,row,i):
 if name=="normalized_g1_v1":
  # Generic bridge for source-family normalizers. Deliberately applies no new
  # quality threshold; g1_screen_v1 owns the existing policy screen.
  t=clean(row.get("text"));group=clean(row.get("source_group"));rid=clean(row.get("id"))
  if not t or not group or not rid:return None
  meta=row.get("meta") or {}
  if isinstance(meta,str):
   try:meta=json.loads(meta)
   except Exception:meta={}
  if not isinstance(meta,dict):meta={}
  return {"text":t},t,group,meta
 if name in ("smoltalk_train0","ultrachat_sft0"):
  raw=row.get("messages")
  if not isinstance(raw,list):return None
  messages=[]
  for r in raw:
   if not isinstance(r,dict) or r.get("role") not in ("user","assistant","system"):
    return None
   text=clean(r.get("content"))
   if text:messages.append({"role":r["role"],"content":text})
  if len(messages)<2 or not any(m["role"]=="user" for m in messages) or not any(m["role"]=="assistant" for m in messages):
   return None
  flattened="\n".join(m["role"]+": "+m["content"] for m in messages)
  group=name+":"+str(row.get("prompt_id") or row.get("source") or "chat")+":"+full_hash(next((m["content"] for m in messages if m["role"]=="user"),flattened))[:24]
  if len(flattened)<100 or len(flattened)>110000:return None
  return {"messages":messages},flattened,group,{"subsource":str(row.get("source") or name)}
 if name=="cosmopedia0":
  t=clean(row.get("text"));p=clean(row.get("prompt"))
  if is_junk(t):return None
  # Heldout groups follow originating prompts; do not use prompt as training text.
  group="cosmopedia:"+full_hash(p or t[:800])[:24]
  return {"text":t},t,group,{"audience":row.get("audience"),"format":row.get("format"),"seed_data":row.get("seed_data")}
 if name=="wikipedia_en0":
  title=clean(row.get("title"));article=clean(row.get("text"))
  t=(title+"\n\n"+article).strip()
  if is_junk(t):return None
  group="wikipedia_en:"+str(row.get("id") or full_hash(title.lower())[:24])
  return {"text":t},t,group,{"title":title,"origin_url":str(row.get("url") or "")[:1024]}
 if name in ("fineweb_dedup0","dclm_edu0","finemath0"):
  t=clean(row.get("text"))
  if is_junk(t):return None
  meta=row.get("metadata") or {}
  if isinstance(meta,str):
   try:meta=json.loads(meta)
   except Exception:meta={}
  if not isinstance(meta,dict):meta={}
  url=str(meta.get("url") or row.get("url") or "")
  host=(urlparse(url).hostname or "").lower()
  host=host[4:] if host.startswith("www.") else host
  group="webdomain:"+host if host else name+":"+full_hash(t[:350])[:24]
  return {"text":t},t,group,{"host":host,"origin_url":url[:1024],"source_id":row.get("id")}
 return None
def run(raw_manifest:Path,out_root:Path,nmax:int,selected:set[str]|None=None):
 j=json.loads(raw_manifest.read_text())
 if j.get("schema")!="t64-pinned-raw-acquisition-v3":raise ValueError("bad raw source manifest")
 if selected is not None:
  unknown=selected-{x["name"] for x in j["source_files"]}
  if unknown:raise ValueError("unknown source selections: "+str(sorted(unknown)))
 out_root.mkdir(parents=True,exist_ok=False)
 counter=Counter();sha_seen=set();sim_bands=defaultdict(list)
 output=[]
 for src in j["source_files"]:
  name=src["name"]
  if selected is not None and name not in selected:continue
  if name not in KNOWN:
   counter[name+":metadata_only_not_admitted"]+=1
   continue
  raw=Path(src["path"])
  if sha256_file(raw)!=src["sha256"]:raise ValueError("raw SHA failed for "+name)
  path=out_root/(name+".jsonl")
  data_hasher=hashlib.sha256()
  accepted=0
  with path.open("xb") as writer:
   pf=pq.ParquetFile(raw)
   for batch in pf.iter_batches(batch_size=512):
    for row in batch.to_pylist():
     counter[name+":examined"]+=1
     doc=prepare(name,row,counter[name+":examined"])
     if not doc:
      counter[name+":rejected_structure_quality"]+=1
      continue
     fields,text,group,meta=doc
     unique=full_hash(text)
     if unique in sha_seen:
      counter[name+":exact_duplicates"]+=1
      continue
     sim=nearhash(text)
     keys=[(b,(sim>>(16*b))&0xffff) for b in range(4)]
     candidates=set()
     for key in keys:candidates.update(sim_bands[key])
     if any((sim^v).bit_count()<=3 for v in candidates):
      counter[name+":near_duplicates_conservative"]+=1
      continue
     sha_seen.add(unique)
     for key in keys:sim_bands[key].append(sim)
     obj={"id":name+":"+unique[:28],"source_id":name,
          "source_group":group,"source_revision":src["revision"],
          "source_license":src["dataset_license"],"temporal_class":"mixed_modern",
          "rights_status":"private_research_only_release_unreviewed",
          "provenance":meta,**fields}
     b=(json.dumps(obj,ensure_ascii=False,separators=(",",":"))+"\n").encode("utf-8")
     writer.write(b);data_hasher.update(b);accepted+=1
     counter[name+":accepted"]+=1
     counter[name+":normalized_bytes"]+=len(b)
     if accepted>=nmax:break
    if accepted>=nmax:break
  output.append({"name":name,"family":KNOWN[name],"path":str(path),
    "sha256":data_hasher.hexdigest(),"bytes":path.stat().st_size,
    "documents":accepted,"raw_sha256":src["sha256"],"revision":src["revision"]})
  print("NORMALIZED",name,accepted,path.stat().st_size,flush=True)
 manifest={"schema":"t64-quality-normalized-inventory-v3",
  "created_utc":datetime.now(timezone.utc).isoformat(),"max_documents_per_source":nmax,
  "source_files":output,"counts":dict(counter),
  "dedup_method":"normalized SHA256 global + sampled 64-bit 4-band SimHash Hamming<=3",
  "near_dedup_certified":False,"source_disjoint_validation_requires_group_splitting":True}
 (out_root/"normalized_inventory.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
 return manifest
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--raw-manifest",type=Path,required=True)
 p.add_argument("--out",type=Path,required=True)
 p.add_argument("--max-documents-per-source",type=int,default=20000)
 p.add_argument("--sources",nargs="+",choices=list(SOURCES),default=None,
                help="Process only the selected pinned source IDs")
 a=p.parse_args()
 if a.max_documents_per_source<1:raise ValueError("max-documents must be positive")
 print("RESULT",json.dumps(run(a.raw_manifest,a.out,a.max_documents_per_source,
                               set(a.sources) if a.sources else None)["counts"],sort_keys=True))
if __name__=="__main__":main()

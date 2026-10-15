#!/usr/bin/env python3
"""Bounded pinned HF dataset acquisition. Raw artifacts are NEVER training-admitted."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

SOURCES = {
 "dolly15k": ("databricks/databricks-dolly-15k", ["databricks-dolly-15k.jsonl"]),
 "oasst1": ("OpenAssistant/oasst1", ["data/train-00000-of-00001-b42a775f407cee45.parquet",
                                  "data/validation-00000-of-00001-134b8fd0c89408b6.parquet"]),
 "no_robots": ("HuggingFaceH4/no_robots", ["data/train_sft-00000-of-00001.parquet",
                                           "data/test_sft-00000-of-00001.parquet"]),
 "tulu3_instruct": ("allenai/tulu-3-sft-personas-instruction-following",
                    ["data/train-00000-of-00001.parquet"]),
}
UA = "Tensor64-reproducible-research-acquisition/2.0"
def fetch(url, limit=4000000):
 req=urllib.request.Request(url,headers={"User-Agent":UA})
 with urllib.request.urlopen(req,timeout=40) as resp:
  raw=resp.read(limit+1)
  if len(raw)>limit:raise ValueError(f"metadata exceeds cap: {url}")
 return raw
def atomic_json(path, record):
 temp=path.with_suffix(path.suffix+".new")
 temp.write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
 os.replace(temp,path)
def download(url,output,cap):
 if output.exists():
  return {"bytes":output.stat().st_size,"sha256":sha256(output),"cached":True}
 tmp=output.with_suffix(output.suffix+".partial")
 if tmp.exists():raise RuntimeError(f"partial download exists (inspect before retry): {tmp}")
 size=0; h=hashlib.sha256()
 req=urllib.request.Request(url,headers={"User-Agent":UA})
 try:
  with urllib.request.urlopen(req,timeout=90) as src,open(tmp,"xb") as dst:
   while True:
    b=src.read(1024*1024)
    if not b:break
    size+=len(b)
    if size>cap:raise ValueError(f"file > {cap} byte bound: {url}")
    dst.write(b);h.update(b)
  os.replace(tmp,output)
 except BaseException:
  if tmp.exists():tmp.unlink()
  raise
 return {"bytes":size,"sha256":h.hexdigest(),"cached":False}
def sha256(path):
 h=hashlib.sha256()
 with open(path,"rb") as f:
  for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--dest",type=Path,required=True)
 p.add_argument("--max-file-mib",type=int,default=250)
 p.add_argument("--only",nargs="*",choices=sorted(SOURCES))
 a=p.parse_args()
 if a.max_file_mib>350 or a.max_file_mib<1:p.error("max-file-mib must be between 1 and 350")
 a.dest.mkdir(parents=True,exist_ok=True)
 record={"schema":"tensor64-instruct-raw-acquisition-v1","training_admission":False,
         "notes":"Raw research archive only: never use directly for training","sources":{}}
 for key in (a.only if a.only else SOURCES):
  repo,paths=SOURCES[key]
  try:
   card=json.loads(fetch("https://huggingface.co/api/datasets/"+repo))
   revision=card["sha"];lic=(card.get("cardData") or {}).get("license")
   entry={"repo":repo,"revision":revision,"dataset_card_license":lic,
          "source_rights_review_required":True,"data_files":[]}
   for name in paths:
    assert name in {x["rfilename"] for x in card.get("siblings",[])},(repo,name)
    dest=a.dest/key/revision/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    url="https://huggingface.co/datasets/"+repo+"/resolve/"+revision+"/"+urllib.parse.quote(name,safe="/")
    result=download(url,dest,a.max_file_mib*1024*1024)
    entry["data_files"].append({"path":name,"pinned_url":url,**result})
    print(key,name,result["bytes"],result["sha256"],flush=True)
   record["sources"][key]=entry
  except Exception as e:
   record["sources"][key]={"repo":repo,"error":type(e).__name__+": "+str(e)}
   print("ERROR",key,str(e),flush=True)
  atomic_json(a.dest/"acquisition_manifest.json",record)
 print("manifest",a.dest/"acquisition_manifest.json")
 if any("error" in v for v in record["sources"].values()):raise SystemExit(2)
if __name__=="__main__":main()

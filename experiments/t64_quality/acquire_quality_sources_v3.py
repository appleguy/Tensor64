#!/usr/bin/env python3
"""Pinned and resumable private Ultra source acquisition. No training or Git-stored corpus."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from datetime import datetime, timezone

# Immutable upstream revisions and LFS SHA256 from the Hugging Face dataset tree API.
SOURCES = {
 "smoltalk_train0": ("HuggingFaceTB/smol-smoltalk", "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc", "data/train-00000-of-00004.parquet", 229710350, "498cd4580014f42c40cfde066573564ed28e3e1548a5566715b615f5ea932856", "apache-2.0", "instruction"),
 "python_edu0": ("HuggingFaceTB/smollm-corpus", "3ba9d605774198c5868892d7a8deda78031a781f", "python-edu/train-00000-of-00002.parquet", 321933475, "36f2f22c267846065b5279ea13109d22f49ee93351fdafd30b24d152c7ce04b1", "odc-by", "metadata-only; not for training"),
 "cosmopedia0": ("HuggingFaceTB/smollm-corpus", "3ba9d605774198c5868892d7a8deda78031a781f", "cosmopedia-v2/train-00000-of-00104.parquet", 1174424341, "5a25721146377d6e7f288c244e991df93e672b8cc3e535fd4aac5da4cdb1491d", "odc-by", "general"),
 "fineweb_dedup0": ("HuggingFaceTB/smollm-corpus", "3ba9d605774198c5868892d7a8deda78031a781f", "fineweb-edu-dedup/train-00000-of-00234.parquet", 2395121191, "220d0c36f13f24046f080dcd9a9339862d6a0e43f214dd430ed20552c265e309", "odc-by", "general"),
 "dclm_edu0": ("HuggingFaceTB/dclm-edu", "dbad8ad71224482740cd9c9d353591adbf62fe04", "data/000_00000.parquet", 2905491151, "69d30589f9497e999406b1ea5bae39b533f8900d60222401655e5a4909892132", "cc-by-4.0", "general"),
 "wikipedia_en0": ("wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa", "20231101.en/train-00000-of-00041.parquet", 420296449, "382e7f6f09e488b24793a7f7cfc659879d5a22da2cf2efec6491665f0c019677", "cc-by-sa-3.0+gfdl", "general"),
 "finemath0": ("HuggingFaceTB/finemath", "e92b25a616738fe95dc186b64dfb19f9c8525594", "finemath-3plus/train-00000-of-00128.parquet", 507607173, "a4f0e7e96b4f6af4a1b597c2fc4a42ec9a997c64ab7da96760c40582a0ac27a5", "odc-by", "reasoning"),
 "ultrachat_sft0": ("HuggingFaceH4/ultrachat_200k", "8049631c405ae6576f93f445c6b8166f76f5505a", "data/train_sft-00000-of-00003-a3ecf92756993583.parquet", 243999189, "afa8fa7426081b2a0e732fb50dbb5cd402a28ad5f0dbe66c0d996d63e7220727", "mit", "instruction"),
}
def sha256_file(path:Path)->str:
 h=hashlib.sha256()
 with path.open("rb") as f:
  for chunk in iter(lambda:f.read(8*1024*1024), b""):h.update(chunk)
 return h.hexdigest()
def one(name:str,root:Path,verify_only:bool,min_free_gib:float)->dict:
 repo,revision,remote,size,sha,license,family=SOURCES[name]
 # Preserve upstream paths for reproducibility; no Git tracking or cache mutation.
 path=root/{"smoltalk_train0":"smoltalk","python_edu0":"python_edu","cosmopedia0":"cosmopedia_v2","fineweb_dedup0":"fineweb_edu_dedup","dclm_edu0":"dclm_edu","wikipedia_en0":"wikipedia_en","finemath0":"finemath","ultrachat_sft0":"ultrachat_sft"}[name]/Path(remote).name
 url=f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{remote}"
 path.parent.mkdir(parents=True,exist_ok=True)
 if not path.is_file():
  if verify_only:raise FileNotFoundError(path)
  if shutil.disk_usage(root).free < size+min_free_gib*1024**3:
   raise RuntimeError(f"free-space floor would be breached fetching {name}")
  partial=path.with_name(path.name+".part")
  cmd=["curl","--fail","--location","--silent","--show-error","--retry","4",
       "--retry-delay","3","--continue-at","-","--output",str(partial),url]
  print("DOWNLOADING",name,url,flush=True)
  subprocess.run(cmd,check=True)
  if partial.stat().st_size!=size or sha256_file(partial)!=sha:
   raise ValueError(f"partial downloaded file failed SHA/size validation: {partial}")
  partial.replace(path)
 actual=path.stat().st_size
 if actual!=size or sha256_file(path)!=sha:
  raise ValueError(f"source checksum mismatch: {path}")
 return {"name":name,"path":str(path.resolve()),"dataset":repo,"revision":revision,
         "remote_path":remote,"url":url,"bytes":actual,"sha256":sha,
         "dataset_license":license,"source_family":family,
         "rights_status":"private_research_only_release_unreviewed",
         "verified_utc":datetime.now(timezone.utc).isoformat()}
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--root",type=Path,required=True)
 ap.add_argument("--sources",nargs="+",choices=list(SOURCES),default=list(SOURCES))
 ap.add_argument("--verify-only",action="store_true")
 ap.add_argument("--min-free-gib",type=float,default=32)
 a=ap.parse_args()
 a.root.mkdir(parents=True,exist_ok=True)
 result=[one(k,a.root,a.verify_only,a.min_free_gib) for k in a.sources]
 manifest=a.root/"verified_source_inventory_v3.json"
 temp=manifest.with_suffix(".tmp")
 temp.write_text(json.dumps({"schema":"t64-pinned-raw-acquisition-v3",
  "source_files":result,"total_verified_bytes":sum(x["bytes"] for x in result),
  "created_utc":datetime.now(timezone.utc).isoformat()},indent=2,sort_keys=True)+"\n")
 temp.replace(manifest)
 print("VERIFIED_FILES",len(result),"VERIFIED_BYTES",sum(x["bytes"] for x in result),"MANIFEST",manifest)
if __name__=="__main__":main()

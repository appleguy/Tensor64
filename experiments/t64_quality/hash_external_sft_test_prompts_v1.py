#!/usr/bin/env python3
"""Create exact first-user-prompt fingerprints from pinned external SmolTalk test.

No test examples are used for training. Output hashes only, private artifacts.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import unicodedata
import pyarrow.parquet as pq
TEST_LFS_SHA="be6773dcce145f3918ff14237b1f765affa427b0b13f6a02d397e665ac908b9a"
def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for x in iter(lambda:f.read(4*1024*1024),b""):h.update(x)
 return h.hexdigest()
def canonical(s):
 return unicodedata.normalize("NFC",s.replace("\r\n","\n").replace("\r","\n")).strip()
def run(test:Path,out:Path):
 if out.exists():raise FileExistsError(out)
 if sha(test)!=TEST_LFS_SHA:raise ValueError("external test source SHA changed")
 hashes=set();count=0
 for batch in pq.ParquetFile(test).iter_batches(batch_size=512):
  for row in batch.to_pylist():
   messages=row["messages"]
   if not isinstance(messages,list):raise ValueError("unexpected external test role list")
   prompt=next((canonical(x["content"]) for x in messages if x.get("role")=="user" and isinstance(x.get("content"),str) and canonical(x["content"])),"")
   if not prompt:continue
   hashes.add(hashlib.sha256(prompt.encode("utf8")).hexdigest());count+=1
 out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text("".join(x+"\n" for x in sorted(hashes)))
 report={"schema":"t64-sft-external-test-prompt-lock-v1","source_test_sha256":TEST_LFS_SHA,
 "test_conversations":count,"unique_test_prompt_sha256":len(hashes),
 "hash_list_sha256":sha(out),"private_test_text_not_exported":True}
 out.with_suffix(".receipt.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print("EXTERNAL_TEST_PROMPT_HASHES",count,len(hashes),report["hash_list_sha256"])
 return report
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--test-parquet",type=Path,required=True)
 p.add_argument("--out",type=Path,required=True)
 a=p.parse_args();run(a.test_parquet,a.out)
if __name__=="__main__":main()

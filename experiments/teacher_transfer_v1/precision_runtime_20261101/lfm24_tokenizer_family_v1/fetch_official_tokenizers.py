"""Download only official public tokenizer.json files at frozen commits.

No model weights, no inference, no private corpus read, no credential output.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download

SOURCES = (
 ("LFM2.5_24B_POST", "LiquidAI/LFM2.5-24B-A2B", "main",
  "695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41"),
 ("LFM2.5_24B_BASE", "LiquidAI/LFM2.5-24B-A2B-Base",
  "9156f24f4a227a259b09011f4e0295aa8f57db01",
  "c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689"),
 ("LFM2_24B_OLDER", "LiquidAI/LFM2-24B-A2B",
  "14a1452eefd62aa7f11e479513873a30462a5fd3", None),
)
def sha(path:Path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(8*1024*1024),b""):
   h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--out",type=Path,required=True)
 args=p.parse_args()
 out=args.out
 if out.exists():
  raise FileExistsError("Never replace prior pinned private tokenizer cache")
 import os
 old=os.umask(0o077)
 try:
  out.mkdir(parents=True,mode=0o700)
 finally:
  os.umask(old)
 api=HfApi()
 results={}
 cache=out/"hf_cache"
 for name,repo,revision,want in SOURCES:
  info=api.model_info(repo_id=repo,revision=revision)
  if not info.sha or len(info.sha)!=40:
   raise ValueError("Unresolved model repository commit: "+name)
  if revision not in ("main",) and info.sha!=revision:
   raise ValueError("Model commit changed: "+name)
  path=Path(hf_hub_download(repo_id=repo,filename="tokenizer.json",
                            revision=info.sha,cache_dir=str(cache)))
  digest=sha(path)
  if want and digest!=want:
   raise ValueError("Published source file SHA mismatch: "+name)
  target=out/(name+".tokenizer.json")
  # verify pinned public file bytes and leave original cache intact.
  with path.open("rb") as f, target.open("xb") as o:
   for b in iter(lambda:f.read(4*1024*1024),b""):
    o.write(b)
  if sha(target)!=digest:raise ValueError("Stored file differed from source blob")
  results[name]={"repo":repo,"resolved_commit":info.sha,"revision_requested":revision,
                 "tokenizer_sha256":digest,"bytes":target.stat().st_size,
                 "label":"PUBLIC_TOKENIZER_ONLY",
                 "stored_name":target.name,
                 "expected_sha256":want,
                 "no_weights_downloaded":True}
  print("PUBLIC_TOKENIZER_VERIFIED",json.dumps({"name":name,
      "commit":info.sha,"sha256":digest,"bytes":target.stat().st_size}),flush=True)
 receipt=out/"PUBLIC_TOKENIZERS_RECEIPT.json"
 with receipt.open("x",encoding="utf8") as f:
  json.dump({"schema":"tensor64-lfm24-original-tokenizer-audit-v1",
             "source_type":"public-official-huggingface",
             "train_data_used":False,"GPU_used":False,
             "model_inference":False,"models":results},f,indent=2,sort_keys=True)
  f.write("\n")
 print("PUBLIC_TOKENIZER_RECEIPT",sha(receipt),flush=True)
if __name__=="__main__":
 main()

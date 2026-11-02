"""Pinned public older LFM2-24B model/tokenizer metadata only; no weights."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from huggingface_hub import hf_hub_download
REPO="LiquidAI/LFM2-24B-A2B"
REV="14a1452eefd62aa7f11e479513873a30462a5fd3"
FILES=("config.json","tokenizer_config.json","generation_config.json")
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):
   h.update(b)
 return h.hexdigest()
def run():
 a=argparse.ArgumentParser()
 a.add_argument("--out",type=Path,required=True)
 arg=a.parse_args()
 root=arg.out
 if root.exists():raise FileExistsError("Original public metadata output exists")
 import os
 old=os.umask(0o077)
 try:root.mkdir(parents=True,mode=0o700)
 finally:os.umask(old)
 md={}
 for f in FILES:
  try:
   src=Path(hf_hub_download(repo_id=REPO,filename=f,revision=REV,
                             cache_dir=str(root/"hf_cache")))
  except Exception as e:
   md[f]={"available":False,"error_type":type(e).__name__}
   continue
  dest=root/f
  with src.open("rb") as h,dest.open("xb") as out:
   out.write(h.read())
  if sha(src)!=sha(dest):raise IOError("Metadata file changed during copy")
  data=json.loads(dest.read_text(encoding="utf8"))
  md[f]={"available":True,"sha256":sha(dest),"bytes":dest.stat().st_size,
        "output_head_vocab":data.get("vocab_size"),
        "model_type":data.get("model_type"),
        "eos_token_id":data.get("eos_token_id"),
        "bos_token_id":data.get("bos_token_id"),
        "pad_token_id":data.get("pad_token_id"),
        "eos_token_name":data.get("eos_token"),
        "max_position_embeddings":data.get("max_position_embeddings"),
        "architecture":data.get("architectures"),
        "license_not_qualified":True}
 manifest=root/"METADATA_RECEIPT.json"
 with manifest.open("x",encoding="utf8") as out:
  json.dump({"schema":"lfm2-older-24B-official-public-metadata-v1",
     "repo":REPO,"commit":REV,
     "no_weights_downloaded":True,"GPU_used":False,
     "data":md},out,sort_keys=True,indent=2);out.write("\n")
 print("OLDER_LFM2_METADATA_READY",json.dumps({"manifest_sha":sha(manifest),"files":md},
      sort_keys=True))
if __name__=="__main__":run()

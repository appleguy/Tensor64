"""Pin official Qwen3.6-35B-A3B tokenizer-only public sources.

Original model checkpoint is NOT downloaded. CPU-only; no GPU, no mutation of
existing teacher sources or student checkpoints.
"""
import hashlib,json
from pathlib import Path
from datetime import datetime,timezone
from huggingface_hub import HfApi,snapshot_download
ROOT=Path(r"F:\Tensor64-TeacherEval\TOKENIZER_COMPARISON_ASCII_20261101\QWEN36_CHECK_V1")
REPO="Qwen/Qwen3.6-35B-A3B"
OUT=ROOT/"QWEN36_PUBLISHED_TOKENIZER_SOURCES.json"
ALLOW=["tokenizer.json","tokenizer_config.json","config.json","generation_config.json",
"chat_template.jinja","special_tokens_map.json","added_tokens.json","vocab.json","merges.txt"]
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def main():
 if OUT.exists():
  d=json.loads(OUT.read_text(encoding="utf8"))
  for name,meta in d["files"].items():
   p=ROOT/"Official"/name
   if not p.is_file() or p.stat().st_size!=meta["bytes"] or sha(p)!=meta["sha256"]:
    raise RuntimeError("existing tokenizer source changed")
  print("QWEN36_SOURCE_ALREADY_PINNED",json.dumps({"repo":d["repo"],"revision":d["revision"],
    "tokenizer_sha256":d["files"]["tokenizer.json"]["sha256"],
    "receipt_sha256":sha(OUT)}),flush=True);return
 api=HfApi();info=api.model_info(REPO,files_metadata=True)
 if info.private or info.gated:raise RuntimeError("no publicly admissible tokenizer source")
 meta={}
 for f in info.siblings:
  if f.rfilename not in ALLOW:continue
  lfs=f.lfs or {}
  digest=lfs.get("sha256") if isinstance(lfs,dict) else getattr(lfs,"sha256",None)
  meta[f.rfilename]={"size":f.size,"lfs_sha256":digest}
 print("QWEN36_PUBLIC_SOURCES",json.dumps({"revision":info.sha,"metadata":meta}),flush=True)
 dest=Path(snapshot_download(repo_id=REPO,revision=info.sha,allow_patterns=ALLOW,
  local_dir=str(ROOT/"Official"),max_workers=3))
 files={}
 for name,s in meta.items():
  p=dest/name
  if not p.is_file() or p.stat().st_size!=s["size"]:
   raise RuntimeError("missing or incomplete tokenizer file "+name)
  digest=sha(p)
  if s["lfs_sha256"] is not None and digest!=s["lfs_sha256"]:
   raise RuntimeError("LFS published sha mismatch "+name)
  files[name]={"bytes":p.stat().st_size,"sha256":digest}
 if "tokenizer.json" not in files:raise RuntimeError("model lacks an official native fast tokenizer")
 report={"schema":"t64-official-Qwen3.6-35B-A3B-tokenizer-source-v1","repo":REPO,
  "revision":info.sha,"observed_utc":datetime.now(timezone.utc).isoformat(),
  "config_tag":info.pipeline_tag,"files":files,"downloaded_weights":False,
  "GPU_initialized":False,"student_training_admitted":False,
  "retention":"preserve source through Nov 30 2026"}
 OUT.parent.mkdir(parents=True,exist_ok=True)
 with OUT.open("x",encoding="utf8") as f:json.dump(report,f,indent=2,sort_keys=True);f.write("\n")
 print("QWEN36_PINNED",json.dumps({"repo":REPO,"revision":info.sha,
   "tokenizer_sha256":files["tokenizer.json"]["sha256"],
   "tokenizer_size":files["tokenizer.json"]["bytes"],"receipt_sha256":sha(OUT)}),flush=True)
if __name__=="__main__":main()

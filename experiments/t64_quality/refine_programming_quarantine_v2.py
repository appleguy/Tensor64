#!/usr/bin/env python3
"""Re-audit only quarantined hashes to recover factual documents overfiltered by v1.

Uses pinned normalized source inventories. No source corpus changes, no training.
v2 deliberately cannot add unreviewed documents to the quarantine; it only
releases records when the refined classifier finds no programming content.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import unicodedata
try:
 import orjson as codec
except ImportError:
 codec=None
try:
 from .filter_programming_documents_v1 import assess,checksum,canonical
except ImportError:
 from filter_programming_documents_v1 import assess,checksum,canonical

def run(old:Path,inventories:list[Path],out:Path):
 if out.exists():raise FileExistsError(out)
 if codec is None:raise RuntimeError("orjson required for bounded selective rescan")
 old_receipt=old.with_suffix(".receipt.json")
 old_report=json.loads(old_receipt.read_text())
 if old_report.get("sha256")!=checksum(old):raise ValueError("v1 quarantine hash changed")
 prior=set(old.read_text().splitlines())
 by_prefix={h[:28]:h for h in prior}
 if len(by_prefix)!=len(prior):raise ValueError("hash prefix collision")
 visited=set();blocked=set();released=Counter();still=Counter();examples={}
 for inventory in inventories:
  manifest=json.loads(inventory.read_text())
  if manifest.get("schema")!="t64-quality-normalized-inventory-v3":raise ValueError("unexpected normalized source inventory")
  for source in manifest["source_files"]:
   name=source["name"]
   if name in ("smoltalk_train0","ultrachat_sft0"):continue
   if name not in ("cosmopedia0","fineweb_dedup0","dclm_edu0","wikipedia_en0","finemath0"):
    raise ValueError("unexpected source family")
   path=Path(source["path"])
   if checksum(path)!=source["sha256"]:raise ValueError("pinned source mutation")
   with path.open("rb") as f:
    for line in f:
     j=codec.loads(line)
     prefix=j.get("id","").rsplit(":",1)[-1]
     if prefix not in by_prefix:continue
     text=canonical(j["text"])
     digest=hashlib.sha256(text.encode("utf8")).hexdigest()
     if digest!=by_prefix[prefix]:raise ValueError("hash collision / source mismatch")
     if digest in visited:continue
     visited.add(digest)
     reason=assess(text,j.get("provenance") or {})
     if reason:
      blocked.add(digest);still[reason]+=1
     else:
      released[name]+=1
      if len(examples)<12:
       examples[digest]={"source":name,"excerpt":text[:180].replace("\n"," ")}
 if visited!=prior:raise ValueError(f"incomplete old quarantine reference: {len(visited)}/{len(prior)}")
 out.parent.mkdir(parents=True,exist_ok=True)
 with out.open("x",encoding="utf8") as f:
  for h in sorted(blocked):f.write(h+"\n")
 receipt={"schema":"t64-programming-document-quarantine-v2",
  "sha_file":str(out),"sha256":checksum(out),"excluded_hashes":len(blocked),
  "released_as_english_facts":sum(released.values()),"released_by_source":dict(released),
  "reclassified_reasons":dict(still),"review_samples_private":examples,
  "parent_quarantine_sha256":checksum(old),
  "source_inventories":[{"path":str(x),"sha256":checksum(x)} for x in inventories],
  "heuristic_not_perfect":True,
  "created_utc":datetime.now(timezone.utc).isoformat()}
 out.with_suffix(".receipt.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
 print("REFINED_QUARANTINE",len(blocked),"RESTORED_FACTUAL_DOCUMENTS",sum(released.values()),flush=True)
 print("REFINED_SHA256",receipt["sha256"],flush=True)
 return receipt
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--old",type=Path,required=True)
 p.add_argument("--inventories",type=Path,nargs="+",required=True)
 p.add_argument("--out",type=Path,required=True)
 a=p.parse_args()
 run(a.old,a.inventories,a.out)
if __name__=="__main__":main()

#!/usr/bin/env python3
"""Train-role-only Qwen3.8 native ↔ Ultra 16K canonical byte-prefix alignment.

Qwen text applies Unicode NFC normalizer, while Ultra Lightning tokenizer may
not. A document must reproduce identical exact UTF-8 text under BOTH before
any source/student logits can be compared at its common output boundaries.
This script only tokenizes 200 original SCO301 TRAIN optimization documents;
it never reads 22 inner dev, Stage A/B, confirmation, lockbox or any models.
"""
from pathlib import Path
from tokenizers import Tokenizer
import argparse,hashlib,json,statistics
from collections import Counter

QWEN_SHA="0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
ULTRA_SHA="b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
TRAIN_SHA="4e3fa4b643be582f7a2cbb1d065b4c7ca4e6aaa7559a3d3229a3852a969e0011"
SPLIT_SHA="467aac36a082f244c425a86a9ede0255109c7bbf990affbb55c96dff4dd9d0bb"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):h.update(b)
    return h.hexdigest()

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for x in ("qwen","ultra","manifest","split","train_root","output"):
  p.add_argument("--"+x.replace("_","-"),type=Path,required=True)
 a=p.parse_args()
 if a.output.exists() or a.output.is_symlink():raise FileExistsError("create-only")
 for f,expected in [(a.qwen,QWEN_SHA),(a.ultra,ULTRA_SHA),(a.manifest,TRAIN_SHA),(a.split,SPLIT_SHA)]:
  if sha(f)!=expected:raise ValueError("pinned input SHA changed: "+str(f))
 q=Tokenizer.from_file(str(a.qwen));u=Tokenizer.from_file(str(a.ultra))
 m=json.loads(a.manifest.read_text(encoding="utf-8"))
 s=json.loads(a.split.read_text(encoding="utf-8"))
 if m.get("data_role")!="train" or s.get("parent_train_manifest_sha256")!=TRAIN_SHA:
  raise ValueError("invalid role")
 selected={x["item_key_sha256"]:x for x in s["optimization"]}
 excluded={x["item_key_sha256"] for x in s["validation"]}
 if len(selected)!=200 or len(excluded)!=22 or set(selected)&excluded:
  raise ValueError("corrupted inner split")
 stat=Counter(); sampled=Counter(); doc_fraction=[]; weird=[]
 for row in m["selected_documents"]:
  if row["item_key_sha256"] not in selected:continue
  f=a.train_root/row["normalized_path"]
  if f.is_symlink() or not f.is_file() or a.train_root.resolve() not in f.resolve().parents:
   raise ValueError("unsafe source file")
  raw=f.read_bytes()
  if len(raw)!=row["utf8_bytes"] or hashlib.sha256(raw).hexdigest()!=row["normalized_sha256"]:
   raise ValueError("source hash mismatch")
  text=raw.decode("utf-8")
  qe=q.encode(text,add_special_tokens=False)
  ue=u.encode(text,add_special_tokens=False)
  stat["documents"]+=1;stat["total_UTF8_bytes"]+=len(raw)
  stat["qwen_tokens_all"]+=len(qe.ids);stat["ultra_tokens_all"]+=len(ue.ids)
  same_q=(q.decode(qe.ids,skip_special_tokens=False)==text)
  same_u=(u.decode(ue.ids,skip_special_tokens=False)==text)
  if not same_q or not same_u:
   stat["documents_with_NFC_or_other_roundtrip_mismatch"]+=1
   if not same_q:stat["qwen_roundtrip_mismatch"]+=1
   if not same_u:stat["ultra_roundtrip_mismatch"]+=1
   continue
  stat["exact_original_text_docs"]+=1
  # Byte offset computed from character offsets at ORIGINAL source text, but
  # exact whole-text roundtrip above is mandatory.
  qa={j:i for i,(_start,j) in enumerate(qe.offsets,1) if 0<j<=len(text)}
  ua={j:i for i,(_start,j) in enumerate(ue.offsets,1) if 0<j<=len(text)}
  common=sorted(set(qa)&set(ua))
  stat["qwen_unique_endpoints"]+=len(qa)
  stat["ultra_unique_endpoints"]+=len(ua)
  stat["common_endpoints"]+=len(common)
  stat["common_interior_endpoints"]+=sum(j<len(text) for j in common)
  doc_fraction.append(len(common)/max(1,len(ua)))
  sample={common[min(len(common)-1,k*len(common)//16)] for k in range(16)} if common else set()
  for end in sample:
   sampled["sampled_common_endpoints"]+=1
   qprefix=q.decode(qe.ids[:qa[end]],skip_special_tokens=False)
   uprefix=u.decode(ue.ids[:ua[end]],skip_special_tokens=False)
   if qprefix==uprefix==text[:end]:
    sampled["exact_prefix_match"]+=1
   else:
    sampled["mismatch"]+=1
 if stat["documents"]!=200:raise ValueError("not all optimization documents processed")
 frac=stat["common_endpoints"]/max(1,stat["ultra_unique_endpoints"])
 report={"schema":"sco301-Qwen3.8-native-to-Ultra16K-prefix-feasibility-v1",
  "evidence":"HOST_CPU_TRAIN_ONLY_UNCLEAN",
  "original_qwen_tokenizer_sha256":QWEN_SHA,"student_ultra_tokenizer_sha256":ULTRA_SHA,
  "source_role":"existing 200 train optimization docs ONLY",
  "train_manifest_sha256":TRAIN_SHA,"inner_split_sha256":SPLIT_SHA,
  "counts":dict(stat),"sampled_exact_decode":dict(sampled),
  "shared_boundary_fraction_of_eligible_Ultra_endpoints":frac,
  "median_per_doc_boundary_overlap":statistics.median(doc_fraction),
  "no_model_loaded_or_GPU_used":True,
  "limits":["NFC normalizer may change decoded bytes; failed documents are excluded",
    "Sampled exact prefixes rather than exhaustive pairwise decodes",
    "No independent source-family leakage or confirmed answer validity",
    "Common decoded prefixes are necessary but insufficient for first-hop exact probability transfer",
    "No actual Qwen probability, quantized model throughput or student inference measured here"]}
 with a.output.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2)
 print(json.dumps({"out":str(a.output),"sha256":sha(a.output),
  "counts":report["counts"],"sampled":report["sampled_exact_decode"],
  "shared_fraction":frac},indent=2))
if __name__=="__main__":main()

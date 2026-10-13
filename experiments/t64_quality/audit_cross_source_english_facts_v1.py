#!/usr/bin/env python3
"""Bounded read-only near-duplicate audit on source-disjoint English factual corpus.

Samples original normalized source docs by reservoir; screens against final compiled
document hashes and quarantine. Not a full semantic contamination certificate.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
try:import orjson
except ImportError:orjson=None
from experiments.t64_quality.normalize_quality_sources_v3 import nearhash
from experiments.t64_quality.build_document_disjoint_corpus_v2 import hash_to_val
from experiments.t64_quality.v2_training_adapter import sha256

def reservoir(paths:list[Path],quarantine:set[str],max_per_source:int,seed:int):
 rng=random.Random(seed)
 pools={}
 stats=Counter()
 for path in paths:
  inv=json.loads(path.read_text())
  if inv.get("schema")!="t64-quality-normalized-inventory-v3":raise ValueError("not normalized inventory")
  for x in inv["source_files"]:
   name=x["name"]
   if name in ("smoltalk_train0","ultrachat_sft0"):continue
   p=Path(x["path"])
   if sha256(p)!=x["sha256"]:raise ValueError("source JSONL changed: "+name)
   sample=[]
   count=0
   with p.open("rb") as f:
    for line in f:
     obj=orjson.loads(line) if orjson else json.loads(line)
     h=hashlib.sha256(obj["text"].encode("utf8")).hexdigest()
     if h in quarantine:continue
     group=obj["source_group"]
     split="val" if hash_to_val(group,30000,"t64-v2-1996") else "train"
     stats[name+":"+split]+=1
     count+=1
     # Only fingerprint retained reservoir candidates, not every source row.
     index=count-1 if len(sample)<max_per_source else rng.randrange(count)
     if index<max_per_source:
      record={"source":name,"split":split,"hash":h,
              "sim":nearhash(obj["text"]),"characters":len(obj["text"])}
      if len(sample)<max_per_source:sample.append(record)
      else:sample[index]=record
   pools[name]=sample
 return pools,stats
def compare(pools):
 bins=defaultdict(list)
 results=Counter();examples=[]
 seen=[]
 for name,values in pools.items():
  for r in values:
   sim=r["sim"]
   neighbors=set()
   for band in range(4):
    key=(band,(sim>>(band*16))&65535)
    neighbors.update(bins[key])
   for j in neighbors:
    old=seen[j]
    if old["hash"]==r["hash"]:continue
    if (old["sim"]^sim).bit_count()<=3:
     if old["split"]!=r["split"]:
      results["sample_cross_split_near_duplicates"]+=1
     if old["source"]!=r["source"]:
      results["sample_cross_source_near_duplicates"]+=1
     if len(examples)<20:examples.append({"a":old["source"]+":"+old["split"],
                                           "b":name+":"+r["split"],"distance":(old["sim"]^sim).bit_count()})
   pos=len(seen);seen.append(r)
   for band in range(4):bins[(band,(sim>>(band*16))&65535)].append(pos)
 return results,examples
def run(inventories:list[Path],quarantine:Path,out:Path,per_source:int):
 if out.exists():raise FileExistsError(out)
 if per_source<100:raise ValueError("small near dedup sample")
 block=set(quarantine.read_text().splitlines())
 pools,stats=reservoir(inventories,block,per_source,1996)
 related,examples=compare(pools)
 lengths={name:{"sampled":len(rows),
  "mean_chars":round(sum(x["characters"] for x in rows)/max(1,len(rows))),
  "train_count":sum(x["split"]=="train" for x in rows),
  "val_count":sum(x["split"]=="val" for x in rows)} for name,rows in pools.items()}
 report={"schema":"t64-english-facts-cross-source-neardup-sample-v1",
  "quarantine_sha256":sha256(quarantine),
  "sample_sizes_and_character_lengths":lengths,
  "population_docs_after_filter_by_source_split":dict(stats),
  "near_duplicate_sample_findings":dict(related),
  "simhash_hamming_threshold":3,"sampled_candidate_pairs":examples,
  "full_semantic_near_duplicate_certification":False,
  "source_inventories_sha256":[sha256(p) for p in inventories]}
 out.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
 print("CROSS_SOURCE_SAMPLE",sum(len(x) for x in pools.values()),"docs",dict(related))
 return report
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--inventories",type=Path,nargs="+",required=True)
 p.add_argument("--quarantine",type=Path,required=True)
 p.add_argument("--out",type=Path,required=True)
 p.add_argument("--per-source",type=int,default=1800)
 a=p.parse_args()
 run(a.inventories,a.quarantine,a.out,a.per_source)
if __name__=="__main__":main()

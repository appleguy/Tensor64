#!/usr/bin/env python3
"""Read-only hash aliasing census for fixed-width learned Engram tables.

Checks source SHA256 pinned in owner-approved training queue, samples
document-interior ngrams only, deduplicates exact ngram keys and counts
distinct keys per shared slot. Outputs *counts only*, never token IDs or text.

Sampled collisions are NOT a full-corpus census or a measured causal explanation.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from experiments.t64_quality.ultra_architecture_sweep import DEFAULT_QUEUE,sha
from experiments.t64_quality.t64cs_hybrid import _H2,_H3,_U32

SLOTS=524287
FAMILIES=("train_fineweb.bin","train_tinystories.bin","train_instruct.bin")
def slots_for(keys:np.ndarray,mods:tuple[int,...],num_slots:int=SLOTS):
 if keys.ndim!=2 or keys.shape[1]!=len(mods) or len(mods) not in (2,3):
    raise ValueError("invalid ngram keys")
 # Compute uint32 multiplicative-XOR identically to CPU PyTorch reference.
 acc=np.zeros(len(keys),dtype=np.uint64)
 for i,mult in enumerate(mods):
    acc ^= ((keys[:,i].astype(np.uint64)*np.uint64(mult)) & np.uint64(_U32))
 return (acc%num_slots).astype(np.int64)

def census_family(path:Path,expected_sha:str,num:int,seed:int)->dict:
 if path.is_symlink() or not path.is_file() or sha(path)!=expected_sha:
    raise RuntimeError("frozen dataset SHA256 differs: "+path.name)
 arr=np.memmap(path,dtype=np.uint16,mode="r")
 if len(arr)<num+3:raise RuntimeError("source too short")
 rng=np.random.default_rng(seed)
 positions=rng.integers(2,len(arr),size=num,dtype=np.int64)
 tokens=np.stack([arr[positions-2],arr[positions-1],arr[positions]],axis=1)
 # Preserve exact doc boundaries: EOS=0; don't count grams crossing EOS.
 mask=(tokens!=0).all(axis=1)
 tokens=tokens[mask]
 result=dict(file=path.name,input_sha256=expected_sha,
             sampled_positions=num,complete_interior_ngrams=int(len(tokens)),
             eos_or_boundary_filtered=num-int(len(tokens)),
             gram_stats={})
 for n in (2,3):
    key=np.ascontiguousarray(tokens[:,3-n:])
    unique=np.unique(key,axis=0)
    h=slots_for(unique,_H2 if n==2 else _H3)
    counts=np.bincount(h,minlength=SLOTS)
    occupied=np.count_nonzero(counts)
    alias_keys=int(len(unique)-occupied)
    overloaded=np.count_nonzero(counts>=2)
    result["gram_stats"][str(n)]={
      "distinct_gram_keys_in_sample":int(len(unique)),
      "hash_slots":SLOTS,
      "occupied_slots":int(occupied),
      "distinct_keys_exceeding_first_per_slot":alias_keys,
      "fraction_unique_keys_aliasing":round(alias_keys/max(1,len(unique)),6),
      "fraction_occupied_slots_overloaded":round(int(overloaded)/max(1,int(occupied)),6),
      "max_distinct_keys_per_slot":int(counts.max()),
      "sampled_interior_occurrences":int(len(key)),
    }
 return result

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--queue",type=Path,default=DEFAULT_QUEUE)
 ap.add_argument("--output",type=Path,required=True)
 ap.add_argument("--samples-per-family",type=int,default=150000)
 ap.add_argument("--seed",type=int,default=1996)
 args=ap.parse_args()
 if args.output.exists() or args.output.is_symlink():raise SystemExit("create-only output exists")
 if not 100<=args.samples_per_family<=1000000:
    raise SystemExit("sample bound 100..1,000,000 required")
 q=json.loads(args.queue.read_text())
 argv=q["jobs"][0]["trainer_argv"]
 source=Path(argv[argv.index("--data-dir")+1])
 res={
  "schema":"t64-private-engram-fixed-hash-alias-census-v1",
  "queue_sha256":sha(args.queue),"private":True,"raw_text_or_token_ids_exported":False,
  "no_checkpoint_or_training_mutation":True,
  "hash_slots":SLOTS,"seed":args.seed,
  "scope":"sampled EOS-interior ngrams; deduplicated within each family; incomplete global collision counts",
  "not_a_proof_of_causal_quality_deficit":True,
  "families":[]
 }
 for i,f in enumerate(FAMILIES):
    stat=census_family(source/f,q["source_data_pins"][f]["sha256"],
                       args.samples_per_family,args.seed+i)
    res["families"].append(stat)
    print(f,"distinct 2/3",[(k,v["distinct_gram_keys_in_sample"],
          v["fraction_unique_keys_aliasing"]) for k,v in stat["gram_stats"].items()],flush=True)
 with args.output.open("x") as fh:
    json.dump(res,fh,indent=2,sort_keys=True);fh.write("\n")
if __name__=="__main__":main()

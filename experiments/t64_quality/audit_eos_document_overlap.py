#!/usr/bin/env python3
"""Read-only full EOS-document exact overlap audit for uint16 training binaries.

Requires SHA256 pins. Detects entire document duplicates at EOS boundaries.
Does not decode text or emit private corpus content. A clean result does not
prove near-duplicate or provenance independence. Results are never trainable.
"""
from __future__ import annotations
import argparse, collections, hashlib, json
from pathlib import Path
import numpy as np

def digest_uint16(arr):
    return hashlib.blake2b(memoryview(arr),digest_size=16).digest()

def sha_file(path:Path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    return h.hexdigest()

def documents(arr, eos_id=0, min_tokens=16):
    starts=np.flatnonzero(arr==eos_id)
    left=0
    for index,end in enumerate(starts):
        end=int(end)
        if end+1-left >= min_tokens:
            yield index,left,end+1
        left=end+1
    if len(arr)-left>=min_tokens:
        yield len(starts),left,len(arr)

def audit(train_path:Path,val_path:Path,train_sha:str,val_sha:str,
          eos_id:int=0,min_tokens:int=16):
    for p,expected in ((train_path,train_sha),(val_path,val_sha)):
        if p.is_symlink() or not p.is_file() or p.stat().st_size%2:
            raise ValueError("unsafe or malformed uint16 source")
        if sha_file(p)!=expected:raise ValueError("SHA256 source pin mismatch")
    train=np.memmap(train_path,dtype=np.uint16,mode="r")
    val=np.memmap(val_path,dtype=np.uint16,mode="r")
    index=collections.defaultdict(list)
    tr_count=0
    for docidx,start,stop in documents(train,eos_id=eos_id,min_tokens=min_tokens):
        d=digest_uint16(train[start:stop])
        index[(stop-start,d)].append((docidx,start,stop))
        tr_count+=1
    matches=[];va_count=0;total_val_tokens=0
    for docidx,start,stop in documents(val,eos_id=eos_id,min_tokens=min_tokens):
        va_count+=1
        length=stop-start
        total_val_tokens+=length
        d=digest_uint16(val[start:stop])
        offsets=index.get((length,d),[])
        found=[]
        for j,tstart,tstop in offsets:
            if np.array_equal(train[tstart:tstop],val[start:stop]):
                found.append({"train_doc_index":j,"train_start":tstart})
        if found:
            matches.append({"validation_doc_index":docidx,"validation_start":start,
                            "tokens":length,"train_matches":found[:8],
                            "train_match_count":len(found)})
    matching_tokens=sum(x["tokens"] for x in matches)
    return {"schema":"t64-eos-document-split-overlap-v1",
            "train_tokens":len(train),"validation_tokens":len(val),
            "eos_id":eos_id,"min_document_tokens":min_tokens,
            "train_sha256":train_sha,"val_sha256":val_sha,
            "train_documents_checked":tr_count,"validation_documents_checked":va_count,
            "validation_documents_exactly_present_in_training":len(matches),
            "validation_tokens_in_whole_doc_exact_matches":matching_tokens,
            "percent_checked_validation_documents_matching":round(100*len(matches)/max(1,va_count),3),
            "percent_checked_validation_tokens_matching":round(100*matching_tokens/max(1,total_val_tokens),3),
            "matches":matches,
            "read_only":True,"training_admission":False,
            "validation_disjointness_proven":False,
            "scope":"whole EOS-delimited documents only, no near-duplicates or partial overlaps"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--queue",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--source",default="tinystories",choices=("fineweb","tinystories","instruct"))
    a=p.parse_args()
    if a.output.exists():raise SystemExit("output exists")
    queue=json.loads(a.queue.read_text())
    argv=queue["jobs"][0]["trainer_argv"]
    root=Path(argv[argv.index("--data-dir")+1])
    train=root/f"train_{a.source}.bin"
    val=root/f"val_{a.source}.bin"
    pins=queue["source_data_pins"]
    result=audit(train,val,pins[train.name]["sha256"],pins[val.name]["sha256"])
    result["source_family"]=a.source
    result["queue_sha256"]=sha_file(a.queue)
    with a.output.open("x") as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print(a.source, result["validation_documents_exactly_present_in_training"],"of",
          result["validation_documents_checked"],"EOS documents duplicated",
          "tokens",result["validation_tokens_in_whole_doc_exact_matches"])
if __name__=="__main__":main()

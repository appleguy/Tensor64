#!/usr/bin/env python3
"""Public-source TinyStories overlap attribution, no source text printed or saved.

Checks published-current HF viewer train/validation rows against exact pinned
local token spans. Current HF commit is NOT evidence of original acquisition
revision. No inference, no training, no new corpus ingestion.
"""
from __future__ import annotations
import argparse,hashlib,json,urllib.parse,urllib.request
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

API="https://datasets-server.huggingface.co/rows"
HF_META="https://huggingface.co/api/datasets/roneneldan/TinyStories"
SOURCE="roneneldan/TinyStories"

def get_json(url):
    request=urllib.request.Request(url,headers={"User-Agent":"Tensor64-provenance-audit/1.0"})
    with urllib.request.urlopen(request,timeout=30) as f:
        return json.load(f)

def rows_url(split,offset,count):
    return API+"?"+urllib.parse.urlencode({
        "dataset":SOURCE,"config":"default","split":split,
        "offset":offset,"length":count})

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()

def check_records(a,b, val,train,tok,manifest,validation_source_start=289,train_source_start=199161):
    matches=manifest["matches"]
    if len(matches)!=50: raise ValueError("expected exactly 50 overlapping documents")
    if len(a)!=50 or len(b)!=50:raise ValueError("HF row service missing records")
    output=[]
    for i,(vrow,trow,m) in enumerate(zip(a,b,matches)):
        vsrc=vrow["row_idx"];tsrc=trow["row_idx"]
        if vsrc != validation_source_start+i or tsrc != train_source_start+i:
            raise ValueError("unexpected published row index")
        if m["validation_doc_index"]!=validation_source_start+i:
            raise ValueError("local validation document index not aligned")
        tm=m["train_matches"][0]
        text_v=vrow["row"]["text"];text_t=trow["row"]["text"]
        if not isinstance(text_v,str) or text_v!=text_t:
            raise ValueError("published upstream train/validation texts differ")
        ids=tok.encode(text_v,add_special_tokens=False).ids+[0]
        n=len(ids)
        if n!=m["tokens"]:raise ValueError("token-length mismatch")
        vstart=m["validation_start"];tstart=tm["train_start"]
        expected=np.asarray(ids,dtype=np.uint16)
        if not np.array_equal(val[vstart:vstart+n],expected):
            raise ValueError("local validation bytes not reproduced from HF")
        if not np.array_equal(train[tstart:tstart+n],expected):
            raise ValueError("local training bytes not reproduced from HF")
        output.append({
            "source_val_row":vsrc,"source_train_row":tsrc,
            "local_val_doc_index":m["validation_doc_index"],
            "local_train_doc_index":tm["train_doc_index"],
            "local_val_token_start":vstart,"local_train_token_start":tstart,
            "length_tokens":n,"source_text_sha256":hashlib.sha256(text_v.encode()).hexdigest()
        })
    return output

def audit(queue_path,overlap_path,source_sha,tokenizer_path,fetch=get_json):
    queue=json.loads(Path(queue_path).read_text())
    overlap=json.loads(Path(overlap_path).read_text())
    if overlap["source_family"]!="tinystories":raise ValueError("incorrect source family")
    pins=queue["source_data_pins"]
    data=Path(queue["jobs"][0]["trainer_argv"][
        queue["jobs"][0]["trainer_argv"].index("--data-dir")+1])
    tp, vp=data/"train_tinystories.bin",data/"val_tinystories.bin"
    for p in (tp,vp):
        if p.is_symlink() or sha(p)!=pins[p.name]["sha256"]:
            raise ValueError("source SHA pin mismatch")
    if sha(tokenizer_path)!=pins["tokenizer/tokenizer.json"]["sha256"]:
        raise ValueError("tokenizer SHA pin mismatch")
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(tokenizer_path))
    before=fetch(HF_META).get("sha")
    if before!=source_sha:raise ValueError("HF current SHA changed before fetch")
    vs=fetch(rows_url("validation",289,50))["rows"]
    tr=fetch(rows_url("train",199161,50))["rows"]
    matched=check_records(vs,tr,np.memmap(vp,dtype=np.uint16,mode="r"),
                          np.memmap(tp,dtype=np.uint16,mode="r"),tok,overlap)
    after=fetch(HF_META).get("sha")
    if after != before:raise ValueError("upstream HEAD changed during verification")
    if sum(x["length_tokens"] for x in matched)!=9309:
        raise ValueError("unexpected duplicated source-token count")
    return {"schema":"t64-upstream-overlap-attribution-v1",
            "dataset":SOURCE,"hf_current_revision_verified":before,
            "hf_original_acquisition_revision":"UNKNOWN_NOT_RECORDED",
            "view":"published HF dataset viewer; not necessarily same acquisition snapshot",
            "source_urls":[rows_url("validation",289,50),rows_url("train",199161,50)],
            "queue_sha256":sha(queue_path),"document_audit_sha256":sha(overlap_path),
            "tokenizer_sha256":sha(tokenizer_path),
            "local_train_sha256":pins[tp.name]["sha256"],
            "local_validation_sha256":pins[vp.name]["sha256"],
            "verified_pairs":len(matched),
            "total_matched_tokens":sum(r["length_tokens"] for r in matched),
            "all_upstream_pairs_text_identical_and_local_token_exact":True,
            "records":matched,
            "training_admission":False,"independent_validation_cleared":False,
            "original_data_modified":False}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--queue",required=True,type=Path)
    ap.add_argument("--overlap",required=True,type=Path)
    ap.add_argument("--tokenizer",required=True,type=Path)
    ap.add_argument("--current-revision",required=True)
    ap.add_argument("--output",required=True,type=Path)
    args=ap.parse_args()
    if args.output.exists():raise SystemExit("output already exists")
    result=audit(args.queue,args.overlap,args.current_revision,args.tokenizer)
    with args.output.open("x") as f:
        json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print("verified source rows",result["verified_pairs"],
          "duplicated tokens",result["total_matched_tokens"],
          "HEAD",result["hf_current_revision_verified"])
if __name__=="__main__":main()

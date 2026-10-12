#!/usr/bin/env python3
"""Create-only isolated validation candidates with known whole-doc overlaps removed.

Not approved independent heldouts! Only removes SHA-confirmed full EOS docs
from frozen original validation; near-duplicate, copyright and source-lineage
checks still pending. Never changes reference binaries or training configs.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def docs(mem,eos=0):
    start=0
    for i in np.flatnonzero(mem==eos):
        stop=int(i)+1
        yield start,stop
        start=stop
    if start<len(mem):yield start,len(mem)

def select_validation(raw,excluded,expected_docs):
    arr=np.memmap(raw,dtype=np.uint16,mode="r")
    boundaries=list(docs(arr))
    if len(boundaries)!=expected_docs:
        raise ValueError("document count mismatch against independent audit")
    if not excluded or not excluded.issubset(set(range(expected_docs))):
        raise ValueError("expected nonempty and in-range exclusion IDs")
    positions=[(i,start,stop) for i,(start,stop) in enumerate(boundaries)
               if i not in excluded]
    return positions

def generate(queue_path,audit_paths,target_dir):
    queue=json.loads(Path(queue_path).read_text())
    argv=queue["jobs"][0]["trainer_argv"]
    root=Path(argv[argv.index("--data-dir")+1])
    pins=queue["source_data_pins"]
    if target_dir.exists() or target_dir.is_symlink():
        raise ValueError("create-only target path must be absent")
    plans=[]
    for family,path in audit_paths.items():
        audit=json.loads(Path(path).read_text())
        if audit["source_family"]!=family or audit["validation_disjointness_proven"]:
            raise ValueError("incorrect or unsafe overlap audit")
        source=root/f"val_{family}.bin"
        train=root/f"train_{family}.bin"
        if source.is_symlink() or train.is_symlink():
            raise ValueError("symlink source rejected")
        if sha(source)!=pins[source.name]["sha256"] or sha(train)!=pins[train.name]["sha256"]:
            raise ValueError("source files differ from pinned queue")
        if audit["val_sha256"]!=pins[source.name]["sha256"] or audit["train_sha256"]!=pins[train.name]["sha256"]:
            raise ValueError("audit not bound to exact frozen input")
        excluded={int(m["validation_doc_index"]) for m in audit["matches"]}
        if len(excluded)!=audit["validation_documents_exactly_present_in_training"]:
            raise ValueError("invalid collision cardinality")
        selected=select_validation(source,excluded,audit["validation_documents_checked"])
        plans.append((family,source,path,excluded,selected))
    target_dir.mkdir(parents=True,exist_ok=False)
    out={"schema":"t64-filtered-validation-candidates-v1",
         "queue_sha256":sha(queue_path),"state":"QUARANTINED_EXACT_WHOLE_DOC_FILTER_ONLY",
         "independent_validation_approved":False,"training_use_authorized":False,
         "source_rights_approved":False,
         "no_near_duplicate_assurance":True,
         "no_source_record_lineage_assurance":True,
         "do_not_use_as_gold_metrics":True,
         "family_files":{}}
    for family,source,audit_path,excluded,selected in plans:
        name=f"QUARANTINE_val_{family}_exact_doc_filter.uint16"
        target=target_dir/name
        orig=np.memmap(source,dtype=np.uint16,mode="r")
        with target.open("xb") as f:
            for _,a,b in selected:f.write(orig[a:b].astype("<u2",copy=False).tobytes())
        output=np.memmap(target,dtype=np.uint16,mode="r")
        if len(output)!=sum(b-a for _,a,b in selected) or int(np.count_nonzero(output==0))!=len(selected):
            raise ValueError("post-write integrity failed")
        out["family_files"][family]={
            "source_val_sha256":sha(source),"source_audit_sha256":sha(audit_path),
            "candidate_name":name,"candidate_sha256":sha(target),
            "candidate_bytes":target.stat().st_size,
            "source_documents":len(selected)+len(excluded),
            "excluded_doc_indices":sorted(excluded),
            "excluded_docs_count":len(excluded),
            "retained_docs_count":len(selected),
            "retained_tokens":len(output),
            "candidate_use":"LOCAL_EXPLORATORY_SANITY_ONLY_NOT_TRAINING_EVALUATION_GOLD"}
    manifest=target_dir/"candidate_manifest.json"
    with manifest.open("x") as f:
        json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--queue",type=Path,required=True)
    p.add_argument("--tinystories-audit",type=Path,required=True)
    p.add_argument("--instruct-audit",type=Path,required=True)
    p.add_argument("--target-dir",type=Path,required=True)
    args=p.parse_args()
    out=generate(args.queue,{
        "tinystories":args.tinystories_audit,"instruct":args.instruct_audit
    },args.target_dir)
    for name,obj in out["family_files"].items():
        print(name,"excluded",obj["excluded_docs_count"],
              "retained",obj["retained_docs_count"],
              "tokens",obj["retained_tokens"])
    print("NO TRAINING OR INDEPENDENT VALIDATION ADMISSION")
if __name__=="__main__":main()

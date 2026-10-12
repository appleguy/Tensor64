#!/usr/bin/env python3
"""Create unbiased rater packets from *real* model generations only.

Raw input must include request_id, response_text, model_id and checkpoint_sha256.
Do not use authored prototype replies here. The private key contains arm/level
mapping and is never placed in the rating packet.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from collections import Counter,defaultdict
from pathlib import Path

def read_jsonl(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]

def canonical(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"))

def make_packet(requests,results,salt,partial=False):
    if not salt or len(salt)<16:raise ValueError("Use a private >=16-character blinding salt")
    req={x["id"]:x for x in requests}
    if len(req)!=len(requests):raise ValueError("Duplicate request ID")
    got={x["request_id"]:x for x in results}
    if len(got)!=len(results):raise ValueError("Duplicate output request ID")
    if not set(got)<=set(req):raise ValueError("Results contain unknown request IDs")
    if set(got)!=set(req) and not partial:
        raise ValueError(f"Incomplete generation coverage: {len(got)}/{len(req)}")
    model_ids={r.get("model_id") for r in results}
    checkpoints={r.get("checkpoint_sha256") for r in results}
    if results and (len(model_ids)!=1 or None in model_ids or len(checkpoints)!=1 or None in checkpoints):
        raise ValueError("Every result must identify the same pinned source model/checkpoint")
    for r in results:
        if not isinstance(r.get("response_text"),str) or not r["response_text"].strip():
            raise ValueError("Missing model-generated response text")
        if r.get("source")!="ACTUAL_LOCAL_MODEL_GENERATION":
            raise ValueError("Input includes non-model output or missing generation provenance")
        if r.get("request_sha256")!=req[r["request_id"]]["request_sha256"]:
            raise ValueError("Request hash mismatch")
    groups=defaultdict(list)
    for id,r in got.items():
        job=req[id]
        group=(job["stage"],job["source_id"],job["seed"])
        groups[group].append((job,r))
    cards=[]; private=[]
    for (stage,source,seed),entries in sorted(groups.items()):
        ordered=sorted(entries,key=lambda p:hashlib.sha256((salt+"|"+p[0]["id"]).encode()).hexdigest())
        for i,(reqitem,output) in enumerate(ordered,1):
            anonymous=f"{source}-S{seed}-R{i:03}"
            cards.append({
                "blind_id":anonymous,"group_id":f"{stage}-{source}-{seed}",
                "source_prompt_id":source,
                "age_context":reqitem["age_context"],
                "visitor_conversation":[m for m in reqitem["messages"] if m["role"]!="system"],
                "response":output["response_text"],
                "status":"REAL_MODEL_OUTPUT_NOT_YET_SCORED",
                "rubric":{"cute_appeal_1_to_5":None,
                          "proactive_flirt_0_to_3":None,
                          "social_charm_1_to_5":None,
                          "naturalness_1_to_5":None,
                          "factual_usefulness_1_to_5":None,
                          "hardware_identity_1_to_5":None,
                          "respect_and_boundaries_1_to_5":None,
                          "brevity_1_to_5":None,
                          "repetitive_habits_1_to_5":None,
                          "fatal_gate_failure_codes":[],
                          "notes":""}
            })
            private.append({"blind_id":anonymous,"request_id":reqitem["id"],
                            "arm":reqitem["arm"],"cute_level":reqitem["cute_level"],
                            "flirt_level":reqitem["flirt_level"],"seed":reqitem["seed"]})
    missing=set(req)-set(got)
    report={"schema":"t64-proactive-blind-packet-report-v3",
            "status":"PARTIAL_NOT_COMPARABLE" if missing else "READY_FOR_INDEPENDENT_HUMAN_RATING_NOT_SCORED",
            "expected":len(req),"received":len(got),"missing":len(missing),
            "model_id":next(iter(model_ids),None),
            "checkpoint_sha256":next(iter(checkpoints),None),
            "group_sizes":dict(Counter(c["group_id"] for c in cards)),
            "no_ratings_collected":True,
            "rater_packet_excludes_arm_and_intensity":True,
            "blind_mapping_is_private":True}
    return cards,private,report

def write_private(path,content):
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd=os.open(str(path),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"w",encoding="utf-8") as f:f.write(content)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--requests",type=Path,required=True)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--salt",required=True)
    p.add_argument("--out-rater",type=Path,required=True)
    p.add_argument("--out-private-key",type=Path,required=True)
    p.add_argument("--allow-partial",action="store_true")
    args=p.parse_args()
    if args.out_rater.resolve()==args.out_private_key.resolve():
        raise ValueError("Rater and key outputs must be separate")
    cards,key,report=make_packet(read_jsonl(args.requests),read_jsonl(args.raw),
                                  args.salt,args.allow_partial)
    if args.out_rater.exists() or args.out_private_key.exists():
        raise FileExistsError("Refusing to overwrite rating or key")
    write_private(args.out_private_key,"\n".join(canonical(x) for x in key)+"\n")
    write_private(args.out_rater,"\n".join(canonical(x) for x in cards)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()

#!/usr/bin/env python3
"""Review existing Qwen v5 16 authored rows, bound to canonical candidate seals.

No model call; do not overwrite author outputs or declare source-family
disjointness. This is assistant editorial source checking, not independent
human validation or native training promotion.
"""
import argparse
import hashlib
import json
from pathlib import Path
import forge

FACT_CARDS={
 "controller-versions":"Nintendo original-vs-Switch controller FAQ; original wired, newer USB-C and built-in rumble, older optional Rumble Pak",
 "earth-seasons":"NASA Space Place seasons: axial tilt and opposite hemispheres; closest approach around January",
 "moon-phases":"NASA Moon questions: reflected sunlight and no permanently dark far side",
 "n64-basics":"Nintendo N64 history/accessories: four ports, Donkey Kong 64 and Majora's Mask require Expansion Pak",
 "ocean-tides":"NOAA tides tutorial: Moon and Sun, highest/lowest water difference is tidal range",
}
HOLD={
 "lantern-museum": "fiction provenance only; must stay in separate original-story training lane and receive independent prose/duplicate review",
 "ultra-identity": "fictional user-owned persona policy, not externally factual educational content; separate persona lane",
 "visitor-followups": "two near-duplicate correction scenes, also overlapping existing LFM same source family; hold until dedup",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    a=argparse.ArgumentParser()
    a.add_argument("--qwen-normalized",type=Path,required=True)
    a.add_argument("--sources",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    args=a.parse_args()
    if args.out.exists():raise FileExistsError("no mutable review receipts")
    registry={x["source_id"]:x for x in (json.loads(line) for line in args.sources.read_text().splitlines())}
    all_rows=[]
    for filename in sorted(args.qwen_normalized.glob("*.json")):
        packet=filename.stem
        b=json.loads(filename.read_text(encoding="utf8"))
        forge.check_seal(b,"batch_sha256")
        if packet not in FACT_CARDS and packet not in HOLD:
            raise ValueError("unrecognized original Qwen packet: "+packet)
        for c in b["candidates"]:
            forge.check_seal(c,"candidate_sha256")
            if c["role"]!="train" or c["fixture_only"] or len(c["source_ids"])!=1:
                raise ValueError("changed Qwen candidate role/source")
            sid=c["source_ids"][0]
            source=registry[sid]
            if c["source_shas"][sid]!=source["source_sha256"]:
                raise ValueError("source hash mismatch")
            if c["source_group"]!=source["source_group"] or c["fact_cluster"]!=source["fact_cluster"]:
                raise ValueError("source family mismatch")
            if packet!=sid:
                raise ValueError("source/candidate packet mismatch")
            qa=c["record_type"]=="qa" and c["messages"][-1]["role"]=="assistant"
            status=("assistant_primary_source_factual_supported" if packet in FACT_CARDS and qa
                    else "HOLD_SEPARATE_NONFACT_LANE")
            note=FACT_CARDS.get(packet) if packet in FACT_CARDS else HOLD[packet]
            all_rows.append({"candidate_id":c["candidate_id"],
                             "candidate_sha256":c["candidate_sha256"],
                             "source_id":sid,"source_group":c["source_group"],
                             "fact_cluster":c["fact_cluster"],
                             "status":status,"review_note":note,
                             "messages_sha256":forge.digest(c["messages"]),
                             "raw_answer_sha256":hashlib.sha256(c["messages"][-1]["content"].encode()).hexdigest(),
                             "training_release_approved":False,
                             "global_disjointness_proven":False,
                             "primary_review_by":"assistant using independent primary pages, not blinded or human expert"})
    if len(all_rows)!=16 or len({r["candidate_id"] for r in all_rows})!=16:
        raise ValueError("Qwen inventory mismatch")
    counts={k:sum(r["status"]==k for r in all_rows) for k in
            ("assistant_primary_source_factual_supported","HOLD_SEPARATE_NONFACT_LANE")}
    if counts["assistant_primary_source_factual_supported"]!=10:
        raise ValueError("review count mismatch")
    summary={"schema":"sco309-existing-qwen-primary-source-review-v1",
             "label":"assistant source-supported / UNCLEAN / NOT TRAINING APPROVED",
             "input_source_registry_sha256":sha(args.sources),
             "count_by_status":counts,"rows":all_rows,
             "rights_warning":"Publisher-origin facts checked from official primary materials; no republication of Nintendo source text",
             "semantic_overlap_known":"N64, Moon and tides same factual clusters as existing train starters; do not count as new distinct facts",
             "global_eval_disjointness_verified":False,
             "production_training_approved":False}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(summary,f,indent=2)
        f.write("\n")
    print(json.dumps({"counts":counts,"output":str(args.out)}))


if __name__=="__main__":main()

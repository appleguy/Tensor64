#!/usr/bin/env python3
"""Compare draft microanswers with immutable SFT pilot using the exact BPE.

This is an offline design exercise, not a model A/B evaluation or training
source. Do not assert preservation of facts, safety or style without review.
"""
from __future__ import annotations
import argparse, hashlib, json, statistics
from pathlib import Path
HERE=Path(__file__).resolve().parent
PILOT=HERE/"staging/ultra_female_sft_shard_00.jsonl"
DRAFT=HERE/"staging/ultra_microanswer_proposals_20.json"

def comparison(pilot:Path, proposals:dict,tokenizer):
    if not isinstance(pilot,list):
        raise TypeError("pilot must be a list of records")
    by_id={r["id"]:r for r in pilot}
    if len(by_id)!=len(pilot):raise ValueError("duplicate pilot IDs")
    results=[];seen=set()
    for p in proposals["proposals"]:
        rid=p["id"]
        if rid in seen or rid not in by_id:raise ValueError("duplicate/missing proposal ID")
        seen.add(rid)
        if p["assistant_index"]!=0 or p["review_status"]!="DRAFT_NOT_REVIEWED":
            raise ValueError("draft not an unreviewed first answer")
        a=by_id[rid]["turns"][1]["content"]
        b=p["proposed_short_answer"]
        if not isinstance(b,str) or not b.strip():raise ValueError("empty microanswer")
        before=len(tokenizer.encode(a,add_special_tokens=False).ids)
        after=len(tokenizer.encode(b,add_special_tokens=False).ids)
        results.append({"id":rid,"lane":by_id[rid]["style_lane"],"original_tokens":before,
                        "proposed_tokens":after,"saved_tokens":before-after,
                        "decode_only_seconds_saved_at_1_5_tps":round((before-after)/1.5,2),
                        "proposed_within_16_tokens":after<=16,
                        "review_status":"PENDING_INDEPENDENT_SEMANTIC_AND_SAFETY_REVIEW"})
    o=[x["original_tokens"] for x in results];n=[x["proposed_tokens"] for x in results]
    return {"schema":"t64-ultra-microanswer-token-comparison-v1","count":len(results),
            "original_median_tokens":statistics.median(o),
            "proposed_median_tokens":statistics.median(n),
            "original_mean_tokens":round(statistics.mean(o),3),
            "proposed_mean_tokens":round(statistics.mean(n),3),
            "median_decode_seconds_before_at_1_5_tps":round(statistics.median(o)/1.5,2),
            "median_decode_seconds_proposed_at_1_5_tps":round(statistics.median(n)/1.5,2),
            "proposals_within_16_tokens":sum(x<=16 for x in n),
            "proposals_over_20_tokens":sum(x>20 for x in n),
            "all_proposals_shorten":all(x["saved_tokens"]>0 for x in results),
            "rate_status":"OWNER_TARGET_NOT_PHYSICAL_MEASUREMENT",
            "style_and_fact_quality":"NOT_MEASURED_REQUIRE_HUMAN_REVIEW",
            "training_admission":False,"comparisons":results}

def run(pilot_path:Path,proposal_path:Path,tokenizer_path:Path,tokenizer=None):
    if tokenizer is None:
        from tokenizers import Tokenizer
        tokenizer=Tokenizer.from_file(str(tokenizer_path))
    records=[json.loads(line) for line in Path(pilot_path).read_text().splitlines() if line.strip()]
    proposed=json.loads(Path(proposal_path).read_text())
    digest=hashlib.sha256(Path(pilot_path).read_bytes()).hexdigest()
    if digest!=proposed["source_pilot_sha256"]:raise ValueError("pilot SHA differs from proposal source")
    results=comparison(records,proposed,tokenizer)
    results.update({"pilot_sha256":digest,
                    "proposals_sha256":hashlib.sha256(Path(proposal_path).read_bytes()).hexdigest(),
                    "tokenizer_sha256":hashlib.sha256(Path(tokenizer_path).read_bytes()).hexdigest()})
    return results
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--pilot",type=Path,default=PILOT)
    ap.add_argument("--proposals",type=Path,default=DRAFT)
    ap.add_argument("--tokenizer",type=Path,required=True)
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    obj=run(args.pilot,args.proposals,args.tokenizer)
    print(json.dumps({k:v for k,v in obj.items() if k!="comparisons"},indent=2))
    if args.out:
        with args.out.open("x") as f:json.dump(obj,f,indent=2,sort_keys=True);f.write("\n")
    return 0
if __name__=="__main__":raise SystemExit(main())

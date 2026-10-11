#!/usr/bin/env python3
"""Read-only exact-token audit for owner-authored precision reply overrides.

Unlike compare_microanswers.py, this supports later assistant turns and
checks the committed compact-v4 source and immutable SFT hashes. A shorter
answer is NOT a quality or training admission decision.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT/"staging/ultra_female_sft_shard_00.jsonl"
V4=ROOT/"staging/ultra_microanswer_proposals_20_v4.json"
OVERRIDE=ROOT/"staging/ultra_owner_precision_reply_overrides_3_v1.json"

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def audit(base=BASE,v4=V4,override=OVERRIDE,tokenizer=None):
    if tokenizer is None:raise ValueError("tokenizer required for accurate BPE counts")
    meta=json.loads(Path(override).read_text())
    if sha(base)!=meta["base_sft_sha256"]:raise ValueError("SFT baseline hash mismatch")
    if sha(v4)!=meta["base_compact_v4_sha256"]:raise ValueError("compact baseline hash mismatch")
    rows={r["id"]:r for r in [json.loads(s) for s in Path(base).read_text().splitlines() if s.strip()]}
    v4_rows={r["id"]:r for r in json.loads(Path(v4).read_text())["proposals"]}
    seen=set();results=[]
    for item in meta["corrections"]:
        rid=item["id"];idx=item["assistant_index"]
        if (rid,idx) in seen or rid not in rows:raise ValueError("duplicate or missing correction")
        seen.add((rid,idx))
        turn=2*idx+1
        original=rows[rid]["turns"][turn]["content"]
        candidate=item["proposed"]
        current=v4_rows[rid]["proposed_short_answer"] if idx==0 and rid in v4_rows else original
        if not candidate.strip() or not original.strip():raise ValueError("empty candidate")
        count=lambda s:len(tokenizer.encode(s,add_special_tokens=False).ids)
        origin_n,base_n,new_n=count(original),count(current),count(candidate)
        results.append({"id":rid,"assistant_index":idx,"original_tokens":origin_n,
                        "current_baseline_tokens":base_n,"proposed_tokens":new_n,
                        "delta_from_current":new_n-base_n,
                        "decode_seconds_at_1_5_tps":round(new_n/1.5,2),
                        "source_type":"short_v4" if idx==0 and rid in v4_rows else "original_followup",
                        "review_status":item["review_status"],
                        "quality_approved":False})
    return {"schema":"t64-ultra-owner-precision-override-audit-v1",
            "source_sft_sha256":sha(base),"baseline_v4_sha256":sha(v4),
            "override_sha256":sha(override),"record_count":len(results),
            "quality_judgment":"PENDING_SEMANTIC_HUMAN_REVIEW",
            "tps_assumption":"1.5 TARGET not measured hardware speed",
            "training_admission":False,"human_approved":False,"records":results}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--tokenizer",type=Path,required=True)
    ap.add_argument("--report",type=Path)
    args=ap.parse_args()
    from tokenizers import Tokenizer
    out=audit(tokenizer=Tokenizer.from_file(str(args.tokenizer)))
    out["tokenizer_sha256"]=sha(args.tokenizer)
    print(json.dumps(out,indent=2))
    if args.report:
        with args.report.open("x") as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
if __name__=="__main__":main()

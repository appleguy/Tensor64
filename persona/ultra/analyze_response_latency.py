#!/usr/bin/env python3
"""Read-only, tokenizer-exact output-length study for Ultra's N64 decode budget.

A fixed 1.0-1.5 tok/s range is an OWNER TARGET, not a measured runtime.
Latency estimates are decode-only and exclude prefill, I/O, retrieval, and
hardware variability. No training, GPU inference, or N64/tape access.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, statistics
from pathlib import Path

DEFAULT_PILOT=Path(__file__).resolve().parent/"staging/ultra_female_sft_shard_00.jsonl"
RATES=(1.0,1.5,2.0)

def percentile(values,percent):
    if not values:
        return None
    ordered=sorted(values)
    return ordered[int((len(ordered)-1)*percent)]

def analyze(pilot_path:Path,tokenizer_path:Path,tokenizer=None):
    if tokenizer is None:
        from tokenizers import Tokenizer
        tokenizer=Tokenizer.from_file(str(tokenizer_path))
    source=pilot_path.read_bytes()
    rows=[json.loads(line) for line in source.decode("utf-8").splitlines() if line.strip()]
    measurements=[]
    for row in rows:
        rid=row["id"]
        for idx,t in enumerate(row["turns"]):
            if t["role"]!="assistant":
                continue
            n=len(tokenizer.encode(t["content"],add_special_tokens=False).ids)
            measurements.append({"id":rid,"assistant_index":(idx//2),"lane":row["style_lane"],
                                 "tokens":n,"words":len(t["content"].split()),
                                 "seconds_at_1_tok_s":n,"seconds_at_1_5_tok_s":round(n/1.5,2),
                                 "seconds_at_2_tok_s":n/2})
    ns=[x["tokens"] for x in measurements]
    lanes={}
    for lane in sorted({r["lane"] for r in measurements}):
        a=[x["tokens"] for x in measurements if x["lane"]==lane]
        lanes[lane]={"turns":len(a),"median_tokens":statistics.median(a),
                     "p90_tokens":percentile(a,.90),"max_tokens":max(a)}
    summary={"records":len(rows),"assistant_turns":len(ns),
             "mean_tokens":round(statistics.mean(ns),3),
             "median_tokens":statistics.median(ns),
             "p90_tokens":percentile(ns,.90),
             "p95_tokens":percentile(ns,.95),
             "max_tokens":max(ns),
             "fraction_16_or_fewer":round(sum(x<=16 for x in ns)/len(ns),4),
             "fraction_24_or_fewer":round(sum(x<=24 for x in ns)/len(ns),4),
             "fraction_32_or_fewer":round(sum(x<=32 for x in ns)/len(ns),4),
             "decode_only_median_seconds_at_1_tok_s":statistics.median(ns),
             "decode_only_median_seconds_at_1_5_tok_s":round(statistics.median(ns)/1.5,2),
             "decode_only_p90_seconds_at_1_5_tok_s":round(percentile(ns,.90)/1.5,2),
             "by_style_lane":lanes}
    digest=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    return {"schema":"t64-ultra-n64-output-budget-audit-v1",
            "input_path":str(pilot_path),"input_sha256":hashlib.sha256(source).hexdigest(),
            "tokenizer_path":str(tokenizer_path),"tokenizer_sha256":digest,
            "tokenizer_vocab_size":tokenizer.get_vocab_size(),
            "assumed_target_tokens_per_second":[1.0,1.5],
            "stretch_target_tokens_per_second":2.0,
            "rate_status":"OWNER_GOAL_NOT_MEASURED_PHYSICAL_HARDWARE",
            "timing_scope":"decode_only_no_prefill_no_retrieval_no_sd_or_pi_stalls",
            "summary":summary,
            "slowest_turns":sorted(measurements,key=lambda r:(-r["tokens"],r["id"]))[:12],
            "turns":measurements,
            "training_admission":False}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--pilot",type=Path,default=DEFAULT_PILOT)
    ap.add_argument("--tokenizer",type=Path,required=True)
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    result=analyze(args.pilot,args.tokenizer)
    print(json.dumps(result["summary"],indent=2,sort_keys=True))
    if args.out:
        with args.out.open("x") as f:
            json.dump(result,f,indent=2,sort_keys=True)
            f.write("\n")
    return 0
if __name__=="__main__":
    raise SystemExit(main())

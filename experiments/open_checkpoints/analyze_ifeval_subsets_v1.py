#!/usr/bin/env python3
"""Read only private Google-IFEval outputs and emit public-safe aggregate metrics.

Bootstrap resamples *paired prompts* rather than independent instruction IDs.
Never export prompts, answers, instruction IDs or individual per-item scores.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path


def read(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def summarize(results):
    n=len(results)
    ni=sum(len(x["follow_instruction_list"]) for x in results)
    assert n>0 and ni>0
    return {"n_prompts":n,"n_instructions":ni,
            "prompt_strict":sum(bool(x["follow_all_instructions"]) for x in results)/n,
            "instruction_strict":sum(sum(x["follow_instruction_list"]) for x in results)/ni}


def paired_bootstrap(a,b,metric="prompt_strict",seed=1996,replicates=5000):
    assert len(a)==len(b) and len(a)>0
    keys1=[x["prompt"] for x in a]
    if keys1 != [x["prompt"] for x in b]:
        raise ValueError("nonmatching prompt identities/orders: cannot pair")
    rng=random.Random(seed)
    n=len(a)
    diffs=[]
    for _ in range(replicates):
        indices=[rng.randrange(n) for _ in range(n)]
        av=summarize([a[i] for i in indices])[metric]
        bv=summarize([b[i] for i in indices])[metric]
        diffs.append(av-bv)
    diffs.sort()
    return {
        "difference_a_minus_b":summarize(a)[metric]-summarize(b)[metric],
        "bootstrap_ci95":[diffs[int(.025*replicates)],diffs[int(.975*replicates)-1]],
        "bootstrap_seed":seed,"replicates":replicates,"n_paired_prompts":n}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory",type=Path,required=True)
    ap.add_argument("--models",default="ibm,liquid")
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    models=args.models.split(",")
    manifest=json.loads((args.directory/"manifest.json").read_text())
    outputs={}
    src={}
    for k in models:
        responses=read(args.directory/(k+".responses.jsonl"))
        for mode in ("strict","loose"):
            rows=read(args.directory/(k+".official")/f"eval_results_{mode}.jsonl")
            if len(rows)!=len(responses) or [x["prompt"] for x in rows]!=[x["prompt"] for x in responses]:
                raise RuntimeError(f"Scored rows do not match model responses {k} {mode}")
            src[k,mode]=rows
        outputs[k]={
            "checkpoint_sha256":manifest["models"][k]["checkpoint_sha256"],
            "strict":summarize(src[k,"strict"]),
            "loose":summarize(src[k,"loose"]),
            "capped_generation_count":sum(x["finish_reason"]=="length" for x in responses),
            "n_outputs":len(responses),
            "median_generated_tokens":sorted(x["generated_tokens"] for x in responses)[len(responses)//2],
            "generation_seconds":manifest["models"][k]["generation_seconds"],
        }
    report={
        "schema":"tensor64-ifeval-subset-aggregate-v1",
        "evidence":"OFFICIAL_GOOGLE_2026_SCORER_PINNED_SUBSET_NOT_FULL_VENDOR_RESULT",
        "upstream_commit":manifest["upstream_commit"],
        "input_dataset_sha256":manifest["upstream_sha256"]["data/input_data.jsonl"],
        "selected_input_sha256":manifest["selection_file_sha256"],
        "count":manifest["selected_count"],"seed":manifest["selection_seed"],
        "max_tokens":manifest["max_tokens"],
        "decoding":manifest["decoding"],
        "models":outputs,
    }
    if len(models)==2:
        a,b=models
        report["paired_comparisons"]={
            mode:{metric:paired_bootstrap(src[a,mode],src[b,mode],metric)
                  for metric in ("prompt_strict","instruction_strict")}
            for mode in ("strict","loose")
        }
        report["pair_order"]=[a,b]
    args.output.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(json.dumps(report,indent=2,sort_keys=True),flush=True)


if __name__=="__main__":
    main()

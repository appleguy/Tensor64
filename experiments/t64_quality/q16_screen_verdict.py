#!/usr/bin/env python3
"""Pinned two-seed, 1024-source-document paired-bootstrap pilot verdict.
Usage: python q16_screen_verdict.py --ce1996 ... --ce1997 ... --kd1996 ...
       --kd1997 ... --output ... [--contrast-name K0-C0]
All inputs must be validated q16_exact_once_scorer receipts, not raw score rows.
"""
import argparse, json, math, os, random
from pathlib import Path

MARGIN=0.003
DRAWS=10000
BOOT_SEED=160241
def require(x,m):
    if not x: raise ValueError(m)
def load(path):
    obj=json.loads(Path(path).read_text())
    require(obj["schema"]=="t64-q16-exact-once-bpb-receipt-v1","wrong scorer receipt")
    require(obj["full_target_coverage"] is True and obj["eos_scored"] is False,
            "not a complete text-only scoring receipt")
    require(obj["documents_scored"]==1024 and obj["bytes_scored"]==4172452
            and obj["target_tokens_scored"]==1003132 and obj["windows_scored"]==4421,
            "score fixture geometry changed")
    require(len(obj["documents"])==1024,"missing per-doc rows")
    return obj

def verdict(receipts,contrast_name="K0-C0",draws=DRAWS,bootstrap_seed=BOOT_SEED):
    require(set(receipts)=={("CE",1996),("CE",1997),("KD",1996),("KD",1997)},
            "two paired arms x two seeds required")
    template=receipts[("CE",1996)]
    keys=("policy","plan_sha256","candidate_sha256","tokenizer_sha256",
          "bytes_scored","target_tokens_scored","windows_scored")
    idx={}
    for (arm,seed),row in receipts.items():
        require(row["arm"]==arm and row["seed"]==seed,"arm/seed mismatch")
        require(all(row[k]==template[k] for k in keys),"receipt identity mismatch")
        require(row["full_target_coverage"] is True,"missing coverage")
        docs={d["doc_sha256"]:d for d in row["documents"]}
        require(len(docs)==1024,"duplicate document hash")
        idx[(arm,seed)]=docs
    order=[d["doc_sha256"] for d in template["documents"]]
    a=idx[("CE",1996)]
    for v in idx.values():
        require(set(v)==set(order),"document sets differ")
        for d in order:
            require(v[d]["utf8_bytes"]==a[d]["utf8_bytes"] and
                    v[d]["scored_tokens"]==a[d]["scored_tokens"] and
                    v[d]["window_count"]==a[d]["window_count"],
                    "document bytes/tokens/windows mismatch")
            require(math.isfinite(v[d]["nll_nats"]) and v[d]["nll_nats"]>=0,"NLL not finite")
    b=[a[d]["utf8_bytes"] for d in order]
    diffs={s:[idx[("KD",s)][d]["nll_nats"]-idx[("CE",s)][d]["nll_nats"] for d in order]
           for s in (1996,1997)}
    total=math.log(2)*sum(b)
    per_seed={str(s):math.fsum(diffs[s])/total for s in (1996,1997)}
    observed=(per_seed["1996"]+per_seed["1997"])/2
    arr=[(x+y)/2 for x,y in zip(diffs[1996],diffs[1997])]
    rng=random.Random(bootstrap_seed)
    samples=[]
    for _ in range(draws):
        draw=[rng.randrange(len(order)) for _ in order]
        n=math.fsum(arr[i] for i in draw)
        den=sum(b[i] for i in draw)*math.log(2)
        samples.append(n/den)
    samples.sort()
    lo=samples[math.floor(0.025*(draws-1))]
    hi=samples[math.ceil(0.975*(draws-1))]
    if observed<=-MARGIN and hi<0 and all(x<0 for x in per_seed.values()):
        decision="SCREEN_GO_NOT_ADOPTION"
    elif observed>=MARGIN and lo>0 and all(x>0 for x in per_seed.values()):
        decision="SCREEN_HARM_TESTED_RECIPE_ONLY"
    else:decision="INCONCLUSIVE"
    return {"schema":"t64-q16-2seed-paired-document-bootstrap-v1",
            "contrast":contrast_name,"decision":decision,"delta_kd_minus_ce_bpb":observed,
            "per_seed_delta":per_seed,"paired_doc_ci95":[lo,hi],
            "margin_bpb":MARGIN,"bootstrap_seed":bootstrap_seed,
            "bootstrap_draws":draws,"bootstrap_rng":"CPython random.MT19937",
            "conditional_on_two_model_seeds":True,
            "doc_count":len(order),"source_bytes":sum(b),
            "policy":template["policy"],"plan_sha256":template["plan_sha256"],
            "candidate_sha256":template["candidate_sha256"],
            "tokenizer_sha256":template["tokenizer_sha256"]}
def main():
    p=argparse.ArgumentParser()
    for name in ("ce1996","ce1997","kd1996","kd1997"):p.add_argument("--"+name,required=True)
    p.add_argument("--contrast-name",default="K0-C0");p.add_argument("--output",required=True)
    a=p.parse_args()
    data={(arm,seed):load(getattr(a,n)) for n,arm,seed in
          [("ce1996","CE",1996),("ce1997","CE",1997),("kd1996","KD",1996),
           ("kd1997","KD",1997)]}
    result=verdict(data,a.contrast_name)
    path=Path(a.output); tmp=Path(str(path)+".tmp")
    with tmp.open("x") as f:
        json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n");f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
    print(json.dumps(result,sort_keys=True))
if __name__=="__main__":main()

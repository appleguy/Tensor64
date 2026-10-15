#!/usr/bin/env python3
"""Zero-shot letter-choice multiple-choice likelihood, source-question locked.

Alternative to scoring natural-language choice strings. All options are printed,
then the probability of answer letters A/B/C/D/E is scored. Per-item choice
order is deterministically rotated independently of gold labels. This is not
official MMLU, IFEval or a post-hoc benchmark rank.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.open_checkpoints.eval_published_slm_v1 import (
    MC, MODEL_PATHS, PINS, jsonl, format_prefix, logp, sha,
)
from experiments.t64_quality.eval_factual_likelihood_v1 import mc_metrics


def prompt_and_answer(item,seed=1996):
    n=len(item["choices"])
    if n>5: raise ValueError("unsupported choices >5")
    rot=int.from_bytes(hashlib.sha256((str(seed)+":"+item["id"]).encode()).digest()[:4],"big")%n
    shuffled=item["choices"][rot:]+item["choices"][:rot]
    answer=(item["answer_index"]-rot)%n
    desc="Choose the one best answer and reply with its letter only.\n"+item["question"]+"\n"
    desc+="\n".join(f"{chr(65+i)}. {choice}" for i,choice in enumerate(shuffled))
    return desc+"\nAnswer:",answer,n,rot


def letter_prefix(tok, question, style):
    # The plain question already contains one Answer: marker; no second marker.
    return question if style == "plain" else format_prefix(tok, question, style)


def run(key,style,items):
    import mlx.core as mx
    from mlx_lm.utils import load
    model,tok=load(str(MODEL_PATHS[key]))
    rows=[];errors=[];now=time.monotonic()
    for j,item in enumerate(items):
        try:
            question,answer,n,rot=prompt_and_answer(item)
            prefix=letter_prefix(tok,question,style)
            v=[logp(model,tok,prefix,chr(65+i)) for i in range(n)]
            rows.append({"id":item["id"],"cat":item["category"],"n":n,
                         "ans":answer,"rotation":rot,
                         "sum":[s for s,t in v],"norm":[s/t for s,t in v],
                         "continuation_token_counts":[t for s,t in v]})
        except Exception as e:errors.append({"id":item["id"],"error":str(e)})
        if (j+1)%100==0:print(key,style,j+1,"/",len(items),"secs",round(time.monotonic()-now,2),flush=True)
    result={"repo":PINS[key][0],"revision":PINS[key][1],
            "model":key,"style":style,"schema":"tensor64-published-slm-letter-choice-v1",
            "checkpoint_sha256":sha(MODEL_PATHS[key]/"model.safetensors"),
            "eval_sha256":sha(MC),"choice_rotation_seed":1996,
            "method":"zero-shot letter-choice conditional log likelihood",
            "scores":mc_metrics(rows) if rows else {},
            "rows":rows,"failures":errors,"seconds":round(time.monotonic()-now,2)}
    print(key,style,"METRICS",result["scores"].get("all"),"errors",len(errors),flush=True)
    del model,tok;mx.clear_cache()
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models",default="ibm,liquid,falcon,smol,mamba")
    ap.add_argument("--styles",default="chat,plain")
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    if not a.out.parent.is_dir(): raise FileNotFoundError(a.out.parent)
    a.out.mkdir(mode=0o700)
    items=jsonl(MC)
    for k in a.models.split(","):
        for style in a.styles.split(","):
            path=a.out/(k+"-"+style+".json")
            if path.exists():raise FileExistsError(path)
            try:
                x=run(k,style,items)
                path.write_text(json.dumps(x,indent=2,sort_keys=True)+"\n")
            except Exception as e:
                print(k,style,"ERROR",repr(e),flush=True)
                path.write_text(json.dumps({"error":repr(e)})+"\n")


if __name__=="__main__":main()

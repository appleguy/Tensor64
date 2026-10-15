#!/usr/bin/env python3
"""Read-only, reproducible published-weight MLX evaluation on Tensor64 locked suites.

Purpose: compare real pre-trained SLM weights on shared factual-likelihood and
short-answer probes. The existing Tensor64 checkpoint-only PyTorch eval cannot
directly load published HF architectures. This adapter reuses its MC scoring
definitions but loads official safetensors/tokenizers with mlx_lm.

NOT an official MMLU/IFEval score, not proof of benchmark cleanliness, not
physical N64 accuracy, and not a certified persona judge. All raw per-item
scores stay in the private local workspace, never tracked by Git.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.t64_quality.eval_factual_likelihood_v1 import mc_metrics
MODEL_ROOT = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/checkpoints/real_open_slms_20261015")
MODEL_PATHS = {
    "ibm": MODEL_ROOT / "ibm-granite-4h-350m",
    "liquid": MODEL_ROOT / "liquid-lfm25-230m",
    "falcon": MODEL_ROOT / "falcon-h1-90m",
    "mamba": MODEL_ROOT / "mamba-130m",
    "smol": ROOT / "eval_outputs/open_checkpoints/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac",
}
PINS = {
    "ibm": ("ibm-granite/granite-4.0-h-350m","3b17b717b8f2f5d305b0a92c1491e239aeda19c8"),
    "liquid": ("LiquidAI/LFM2.5-230M","40cb2ad3b3044d5a41eee083a6103c8b523afa45"),
    "falcon": ("tiiuae/Falcon-H1-Tiny-90M-Instruct","e6389502a0b12cd8da894b395ba5bf7436873b16"),
    "mamba": ("state-spaces/mamba-130m-hf","1e76775f628fbf1350fbe4dbb3d971ba64af25a1"),
    "smol": ("HuggingFaceTB/SmolLM2-135M-Instruct","12fd25f77366fa6b3b4b768ec3050bf629380bac"),
}
MC = ROOT / "experiments/t64_quality/factual_likelihood_v1/items_v1.jsonl"
FREE = ROOT / "experiments/t64_quality/factual_likelihood_v1/freeform_v1.jsonl"
RETRO = ROOT / "training_material/retro_eval_300_v3.jsonl"
RETRO_LOCK = ROOT / "training_material/retro_eval_300_v3.lock.json"
EF = ROOT / "experiments/t64_quality/eval_english_facts_128_v1.jsonl"


def sha(path: Path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def jsonl(path: Path) -> list[dict]:
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def select_stratified(items, per_cat, seed=1996):
    groups=collections.defaultdict(list)
    for x in items: groups[x["category"]].append(x)
    rng=random.Random(seed)
    selected=[]
    for cat in sorted(groups):
        arr=groups[cat]
        selected.extend(sorted(rng.sample(arr,min(per_cat,len(arr))),key=lambda x:x["id"]))
    return selected


def judge_ready_config(key: str, folder: Path) -> None:
    from mlx_lm.utils import _get_classes
    c=json.loads((folder/"config.json").read_text())
    from pathlib import Path as _Path
    import inspect
    _get_classes(c)
    for required in ("model.safetensors","tokenizer.json"):
        if not (folder/required).is_file():
            raise FileNotFoundError(f"{key}: {required} missing")
    if c["model_type"] == "granitemoehybrid" and c.get("num_local_experts",0)!=0:
        raise ValueError("unsupported MoE checkpoint unexpected")


def format_prefix(tok, question, style):
    if style=="plain": return question.rstrip() + "\nAnswer:"
    if style=="chat":
        # Model-specific official chat template, without generating gold in the prompt.
        return tok.apply_chat_template([{"role":"user","content":question}],add_generation_prompt=True,tokenize=False)
    raise ValueError(style)


def token_ids(tok, text):
    try: return tok.encode(text,add_special_tokens=False)
    except TypeError: return tok.encode(text)


def logp(model, tok, prefix: str, answer: str, max_tokens=512):
    import mlx.core as mx
    p=token_ids(tok,prefix); c=token_ids(tok," "+answer)
    if not p or not c: raise ValueError("empty prefix or continuation")
    if len(p)+len(c)>max_tokens: raise ValueError(f"context_exceeded_{len(p)+len(c)}")
    inputs=mx.array([p+c])
    logits=model(inputs)
    if isinstance(logits,tuple): logits=logits[0]
    pred=logits[0,len(p)-1:len(p)+len(c)-1,:].astype(mx.float32)
    target=mx.array(c,dtype=mx.int32)
    selected=mx.take_along_axis(pred,target[:,None],axis=-1)[:,0]
    lp=selected-mx.logsumexp(pred,axis=-1)
    score=float(mx.sum(lp).item())
    return score,len(c)


def sample_freeform(items, n):
    rng=random.Random(2002)
    if n>=len(items): return items
    return sorted(rng.sample(items,n),key=lambda x:x["id"])


def answer_preferences(model,tok,records,style,label,answer_field,prompt_field,require_id=None):
    result=[]; errors=[]; n=len(records)
    for j,x in enumerate(records):
        try:
            prefix=format_prefix(tok,x[prompt_field],style)
            true=x[answer_field]
            wrong=records[(j+max(1,n//3))%n][answer_field]
            a,na=logp(model,tok,prefix,true)
            b,nb=logp(model,tok,prefix,wrong)
            result.append({"id":x["id"],"category":x.get("category",x.get("kind",label)),
                           "reference_nll_token":-a/na,
                           "wrong_nll_token":-b/nb,
                           "reference_preferred":a/na>b/nb,"answer_tokens":na})
        except Exception as e:errors.append({"id":x["id"],"error":str(e)})
    return {
        "metric":"reference_vs_rotated_wrong_answer_mean_per_token_NLL",
        "note":"weak diagnostic, borrowed answer is not verified incorrect; answer likelihood differs by tokenizer",
        "n":len(result),
        "reference_preference_accuracy":sum(x["reference_preferred"] for x in result)/len(result) if result else None,
        "reference_mean_nll_per_token":sum(x["reference_nll_token"] for x in result)/len(result) if result else None,
        "rows":result,"errors":errors,
    }


def eval_model(key, opts, selected, freeform, retro, english, outdir):
    import mlx.core as mx
    from mlx_lm.utils import load
    folder=MODEL_PATHS[key]
    judge_ready_config(key, folder)
    path=outdir/(key+".json")
    if path.exists(): raise FileExistsError(path)
    start=time.monotonic()
    print(key,"loading actual checkpoint",flush=True)
    model,tok=load(str(folder))
    checkpoint_hash=sha(folder/"model.safetensors")
    print(key,"loaded", "sha256",checkpoint_hash[:16], "secs",round(time.monotonic()-start,2),flush=True)
    output={
        "schema":"t64-published-slm-shared-eval-v1",
        "model":key,"repo":PINS[key][0],"revision":PINS[key][1],"checkpoint_sha256":checkpoint_hash,
        "eval_assets":{"factual_mc":sha(MC),"freeform":sha(FREE),"retro_300":sha(RETRO),"english_128":sha(EF)},
        "protocol":{"mlx_lm_version":"0.32.0","format_styles":opts.styles,"per_category":opts.per_category,
                    "n_freeform":opts.freeform,"n_retro":opts.retro,"n_english":opts.english,
                    "choice_metric":"mean and summed conditional log likelihood, no generated option-letter parser",
                    "seed":1996, "generation":False,"quantized":False},
        "style_results":{},"elapsed_seconds":None,
    }
    for style in opts.styles.split(","):
        try:
            first=format_prefix(tok,selected[0]["question"],style)
            if not isinstance(first,str):raise ValueError("non-string chat prefix")
        except Exception as e:
            output["style_results"][style]={"unavailable":str(e)}
            continue
        scores=[];failures=[]
        for ix,item in enumerate(selected):
            try:
                prefix=format_prefix(tok,item["question"],style)
                v=[logp(model,tok,prefix,z) for z in item["choices"]]
                scores.append({"id":item["id"],"cat":item["category"],"n":len(v),
                               "norm":[s/n for s,n in v],"sum":[s for s,n in v],
                               "answer_token_counts":[n for s,n in v],
                               "ans":item["answer_index"]})
            except Exception as e: failures.append({"id":item["id"],"error":str(e)})
            if (ix+1)%max(1,opts.progress_every)==0:
                print(key,style,"mc",ix+1,"/",len(selected),"elapsed",round(time.monotonic()-start,1),flush=True)
        summary=mc_metrics(scores) if scores else {}
        output["style_results"][style]={
            "mc":{"metrics":summary,"scored":len(scores),"failed":len(failures),
                  "question_ids":[x["id"] for x in selected],
                  "rows":scores,"errors":failures},
            "freeform":answer_preferences(model,tok,freeform,style,"freeform","reference","question"),
            "retro":answer_preferences(model,tok,retro,style,"retro","gold_answer","question"),
            "english":answer_preferences(model,tok,english,style,"english","expected","prompt")
        }
        print(key,style,"complete",summary.get("all"),flush=True)
    output["elapsed_seconds"]=round(time.monotonic()-start,2)
    path.write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")
    print(key,"FINISHED output",path,"seconds",output["elapsed_seconds"],flush=True)
    del model,tok
    mx.clear_cache()
    return output


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--models",default="ibm,liquid",help="comma separated: ibm,liquid,falcon,smol,mamba")
    a.add_argument("--per-category",type=int,default=12)
    a.add_argument("--freeform",type=int,default=12)
    a.add_argument("--retro",type=int,default=12)
    a.add_argument("--english",type=int,default=12)
    a.add_argument("--styles",default="plain",help="plain,chat or both comma-separated")
    a.add_argument("--progress-every",type=int,default=10)
    a.add_argument("--output",type=Path,required=True)
    o=a.parse_args()
    if any(n<0 for n in (o.per_category,o.freeform,o.retro,o.english)) or o.per_category<1:
        a.error("sample counts must be nonnegative, per-category must be positive")
    if o.output.exists(): raise FileExistsError(o.output)
    if not o.output.parent.is_dir(): raise FileNotFoundError(o.output.parent)
    lock=json.loads(RETRO_LOCK.read_text())
    if lock["sha256"]!=sha(RETRO) or lock["rows"]!=300:raise ValueError("retro frozen digest invalid")
    selected=select_stratified(jsonl(MC),o.per_category)
    freeform=sample_freeform(jsonl(FREE),o.freeform)
    retro=sample_freeform([x for x in jsonl(RETRO) if x["kind"]=="factual_anchor"],o.retro)
    english=sample_freeform(jsonl(EF),o.english)
    o.output.mkdir(mode=0o700)
    model_results={}
    for key in o.models.split(","):
        if key not in MODEL_PATHS: raise ValueError("unsupported model "+key)
        try: model_results[key]=eval_model(key,o,selected,freeform,retro,english,o.output)
        except Exception as e:
            model_results[key]={"error":repr(e)}
            print(key,"FAILED",repr(e),flush=True)
    summary={}
    for key,result in model_results.items():
        x=result.get("style_results") or {}
        summary[key]={"error":result.get("error"),
                      "styles":{sty:{
                        "mc":v.get("mc",{}).get("metrics",{}).get("all"),
                        "freeform":v.get("freeform",{}).get("reference_preference_accuracy"),
                        "retro":v.get("retro",{}).get("reference_preference_accuracy"),
                        "english":v.get("english",{}).get("reference_preference_accuracy"),
                        "unavailable":v.get("unavailable")} for sty,v in x.items()}}
    (o.output/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print("SUMMARY",json.dumps(summary,sort_keys=True),flush=True)


if __name__=="__main__":main()

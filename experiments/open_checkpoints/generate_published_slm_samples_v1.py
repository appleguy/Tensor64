#!/usr/bin/env python3
"""Qualitative paired generation, NOT a scored or automatically judged benchmark.

Uses real checkpoint + its tokenizer, deterministic greedy 64-token cap,
and pre-existing frozen English-facts and N64 embodiment prompts. Outputs
are local-private for human review. Does not change model training/weights.
"""
import argparse
import json
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.open_checkpoints.eval_published_slm_v1 import MODEL_PATHS,PINS,EF,jsonl,format_prefix,sha
PERSONA=ROOT/"persona/ultra/eval/ultra_embodied_n64_eval_40_v1.jsonl"


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models",default="ibm,liquid,falcon,smol,mamba")
    ap.add_argument("--max-tokens",type=int,default=64)
    ap.add_argument("--outdir",type=Path,required=True)
    a=ap.parse_args()
    if a.outdir.exists():raise FileExistsError(a.outdir)
    if not a.outdir.parent.is_dir():raise FileNotFoundError(a.outdir.parent)
    import mlx.core as mx
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.utils import load
    a.outdir.mkdir(mode=0o700)
    english=jsonl(EF)
    persona=jsonl(PERSONA)
    # Use up-front fixed indices, not chosen based on model outputs.
    probes=[{"id":x["id"],"kind":"English facts","prompt":x["prompt"]} for x in
            [english[i] for i in (0,1,2,3,7,13,18,29)]]
    probes += [{"id":x["id"],"kind":"N64 embodiment / NOT judgeable for general models","prompt":x["user_prompt"]}
               for x in [persona[i] for i in (0,3,14,28)]]
    for name in a.models.split(","):
        dest=a.outdir/(name+".json")
        if dest.exists():raise FileExistsError(dest)
        try:
            model,tok=load(str(MODEL_PATHS[name]))
            out={"schema":"t64-published-slm-generations-v1","name":name,
                 "repo":PINS[name][0],"revision":PINS[name][1],
                 "checkpoint_sha256":sha(MODEL_PATHS[name]/"model.safetensors"),
                 "eval_facts_sha256":sha(EF),"persona_sha256":sha(PERSONA),
                 "decoding":"greedy MLX, max_tokens="+str(a.max_tokens),
                 "status":"QUALITATIVE_UNSCORED","rows":[]}
            for probe in probes:
                try:
                    style="plain" if name=="mamba" else "chat"
                    prompt=format_prefix(tok,probe["prompt"],style)
                    start=time.monotonic()
                    text=generate(model,tok,prompt,max_tokens=a.max_tokens,
                                  sampler=make_sampler(temp=0.0),verbose=False)
                    out["rows"].append({**probe,"style":style,"completion":text,
                                        "elapsed_seconds":round(time.monotonic()-start,2)})
                    print(name,probe["id"],"tokens_cap",a.max_tokens,"preview",repr(text[:110]),flush=True)
                except Exception as e:
                    out["rows"].append({**probe,"error":str(e)})
                    print(name,probe["id"],"ERROR",str(e),flush=True)
            dest.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
            del model,tok;mx.clear_cache()
        except Exception as e: print(name,"MODEL_ERROR",repr(e),flush=True)


if __name__=="__main__":
    main()

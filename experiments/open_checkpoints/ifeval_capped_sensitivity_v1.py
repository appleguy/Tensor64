#!/usr/bin/env python3
"""Re-score a completed IFEval run after *only* re-decoding length-capped rows.

Reruns are deterministic with the exact same original weights/chat prompt,
greedy decoding, and a larger output cap. Uncapped responses remain bit-for-bit
identical. Derived results must NOT be called an independent heldout benchmark.
"""
from __future__ import annotations
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.open_checkpoints.eval_published_slm_v1 import MODEL_PATHS,sha
from experiments.open_checkpoints.run_official_ifeval_mlx_v1 import score_with_official_google,read_and_validate_source


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def redecode_capped(model_name, original, input_rows, max_tokens):
    import mlx.core as mx
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.utils import load
    path=MODEL_PATHS[model_name]
    model,tok=load(str(path))
    output=[]
    touched=0
    t0=time.monotonic()
    for idx,(old,inp) in enumerate(zip(original,input_rows)):
        if old["prompt"]!=inp["prompt"] or old["key"]!=inp["key"]:
            raise ValueError("Source input/response order mismatch")
        if old["finish_reason"]!="length":
            output.append(old)
            continue
        prompt=tok.apply_chat_template([{"role":"user","content":inp["prompt"]}],
                 tokenize=False,add_generation_prompt=True)
        text=[];final=None
        for response in stream_generate(model,tok,prompt=prompt,
              max_tokens=max_tokens,sampler=make_sampler(temp=0.0)):
            text.append(response.text)
            final=response
        if final is None: raise RuntimeError("zero-token generation")
        completion="".join(text)
        if not completion.startswith(old["response"][:min(100,len(old["response"]))]):
            raise RuntimeError(f"Longer generation disagrees with original greedy prefix on key {inp['key']}")
        output.append({"key":inp["key"],"prompt":inp["prompt"],
                       "response":completion,"generated_tokens":final.generation_tokens,
                       "finish_reason":final.finish_reason or "not_reported",
                       "prompt_tokens":final.prompt_tokens})
        touched+=1
        print(model_name,"extended capped",touched,"key",inp["key"],
              "tokens",final.generation_tokens,"finish",final.finish_reason,flush=True)
    del model,tok
    mx.clear_cache()
    return output,touched,round(time.monotonic()-t0,2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True,type=Path)
    p.add_argument("--models",default="ibm,liquid")
    p.add_argument("--max-tokens",default=1536,type=int)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    read_and_validate_source()
    old_manifest=json.loads((a.source/"manifest.json").read_text())
    if a.max_tokens<=old_manifest["max_tokens"]:raise ValueError("extension must be larger")
    if a.out.exists(): raise FileExistsError(a.out)
    if not a.out.parent.is_dir():raise FileNotFoundError(a.out.parent)
    a.out.mkdir(mode=0o700)
    source_input=a.source/"input_data.jsonl"
    new_input=a.out/"input_data.jsonl"
    if sha(source_input)!=old_manifest["selection_file_sha256"]:
        raise RuntimeError("Source selection digest changed")
    shutil.copyfile(source_input,new_input)
    original_inputs=rows(source_input)
    new_manifest={**old_manifest,
        "max_tokens":a.max_tokens,
        "score":"Unmodified pinned Google IFEval strict and loose",
        "derivation":"Only length-capped prompts redecoded with extended max tokens; others byte-identical",
        "source_sample_sha256":sha(source_input),
        "previous_cap":old_manifest["max_tokens"],
        "models":{}}
    for key in a.models.split(","):
        prior=old_manifest["models"][key]
        weight_sha=sha(MODEL_PATHS[key]/"model.safetensors")
        if prior["checkpoint_sha256"]!=weight_sha:
            raise RuntimeError("Original weight SHA mismatch")
        old_responses=rows(a.source/(key+".responses.jsonl"))
        if len(old_responses)!=len(original_inputs):
            raise RuntimeError("Original run incomplete")
        responses,touched,sec=redecode_capped(key,old_responses,original_inputs,a.max_tokens)
        f=a.out/(key+".responses.jsonl")
        with f.open("x") as o:
            for row in responses: o.write(json.dumps(row,ensure_ascii=False)+"\n")
        score=score_with_official_google(new_input,f,a.out/(key+".official"))
        new_manifest["models"][key]={
            **prior,"capped":sum(z["finish_reason"]=="length" for z in responses),
            "generation_seconds":(prior.get("generation_seconds") or 0)+sec,
            "generations_sha256":sha(f),
            "extended_row_count":touched,"extension_seconds":sec,
            "score":score}
        (a.out/"manifest.json").write_text(json.dumps(new_manifest,indent=2,sort_keys=True)+"\n")
        print(key,"OLD_STRICT",prior["score"]["strict"]["prompt_all_fraction"],
              "NEW_STRICT",score["strict"]["prompt_all_fraction"],"touched",touched,flush=True)


if __name__=="__main__":
    main()

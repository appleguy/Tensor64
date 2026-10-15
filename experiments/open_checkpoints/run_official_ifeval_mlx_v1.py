#!/usr/bin/env python3
"""Generate REAL model outputs and run the PINNED UNMODIFIED Google IFEval scorer.

Official input and scorer live in a private immutable revision-pinned directory
(not vendored in Tensor64). A deterministic subset run must NEVER be described
as an official full benchmark score. No model-training or hardware side effects.

Example:
  .venv/bin/python experiments/open_checkpoints/run_official_ifeval_mlx_v1.py \
    --models ibm,liquid --limit 24 --max-tokens 640 \
    --output-root /Volumes/NVM/Tensor64-Private/working/t64q1/ifeval_runs/pilot24
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from experiments.open_checkpoints.eval_published_slm_v1 import MODEL_PATHS,PINS,sha

UPSTREAM_SHA = "e6890f85757dd84e27ca6df2dd30651dafad28e0"
SOURCE_ROOT = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/ifeval_official_20261015")
UPSTREAM = SOURCE_ROOT / "instruction_following_eval"
SOURCE_SHA = {
    "evaluation_main.py":"e6df07a04d25a0e7134933ba2400c26e0129a243e449c88df55043e583fc4b4a",
    "evaluation_lib.py":"35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c",
    "instructions.py":"60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
    "instructions_registry.py":"ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc",
    "instructions_util.py":"a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b",
    "data/input_data.jsonl":"67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49",
}
SCORER_PY = SOURCE_ROOT / "scorer-venv/bin/python"


def sample_rows(rows: list[dict], limit: int, seed: int):
    if not 0<=limit<=len(rows):
        raise ValueError(f"sample limit must be 0..{len(rows)}")
    if not limit or limit==len(rows): return rows
    rng=random.Random(seed)
    sample_keys={x["key"] for x in rng.sample(rows,limit)}
    return [x for x in rows if x["key"] in sample_keys]


def read_and_validate_source():
    for relative,sha256 in SOURCE_SHA.items():
        path=UPSTREAM/relative
        if not path.is_file() or sha(path)!=sha256:
            raise RuntimeError(f"Official pinned IFEval source integrity failure: {relative}")
    if not SCORER_PY.is_file(): raise RuntimeError("Private scorer venv absent")
    rows=[json.loads(line) for line in (UPSTREAM/"data/input_data.jsonl").read_text().splitlines()
          if line.strip()]
    if len(rows)!=541 or len({x["key"] for x in rows})!=541:
        raise RuntimeError("IFEval data count/keys do not match pinned 541 prompts")
    return rows


def score_with_official_google(input_file: Path,response_file: Path,result_dir:Path):
    # Keep raw official outputs immutable across replay/recovery; a prior scorer
    # may have succeeded before the aggregate reporter encountered an error.
    if result_dir.exists():
        for kind in ("strict","loose"):
            if not (result_dir/f"eval_results_{kind}.jsonl").is_file():
                raise RuntimeError(f"Incomplete prior official scorer output in {result_dir}")
    else:
        result_dir.mkdir(mode=0o700)
        env=os.environ.copy()
        env["PYTHONPATH"]=str(SOURCE_ROOT)
        env["NLTK_DATA"]=str(SOURCE_ROOT/"nltk_data")
        result=subprocess.run([str(SCORER_PY),"-m","instruction_following_eval.evaluation_main",
            "--input_data="+str(input_file),
            "--input_response_data="+str(response_file),
            "--output_dir="+str(result_dir)],
            env=env,cwd=str(SOURCE_ROOT),capture_output=True,text=True,timeout=120)
        (result_dir/"official_stdout.txt").write_text(result.stdout)
        (result_dir/"official_stderr.txt").write_text(result.stderr)
        if result.returncode!=0:
            raise RuntimeError(f"Unmodified official scorer failed rc={result.returncode}: {result.stderr[-1100:]}")
    summary={}
    for mode in ("strict","loose"):
        results=[json.loads(a) for a in (result_dir/f"eval_results_{mode}.jsonl").read_text().splitlines()
                 if a.strip()]
        n=len(results)
        instruction_count=sum(len(r["follow_instruction_list"]) for r in results)
        instruction_correct=sum(sum(r["follow_instruction_list"]) for r in results)
        summary[mode]={
            "prompts":n,
            "prompt_all_fraction":sum(r["follow_all_instructions"] for r in results)/n,
            "instructions":instruction_count,
            "instruction_fraction":instruction_correct/instruction_count,
            "category_fraction":{
                c:{"passed":sum(items),"total":len(items)}
                for c,items in sorted(_group_by_category(results).items())
            }
        }
    return summary


def _group_by_category(results):
    from collections import defaultdict
    d=defaultdict(list)
    for r in results:
        for id,followed in zip(r["instruction_id_list"],r["follow_instruction_list"]):
            d[id.split(":")[0]].append(bool(followed))
    return d


def generate_model(key,rows,output_dir,max_tokens:int):
    import mlx.core as mx
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.utils import load

    path=output_dir/(key+".responses.jsonl")
    if path.exists():
        raise FileExistsError(f"Do not overwrite prior model responses: {path}")
    start=time.monotonic()
    print(key,"loading real original weights",flush=True)
    model,tok=load(str(MODEL_PATHS[key]))
    model_hash=sha(MODEL_PATHS[key]/"model.safetensors")
    capped=0
    with path.open("x",encoding="utf-8") as f:
        for ix,row in enumerate(rows):
            prompt=tok.apply_chat_template(
                [{"role":"user","content":row["prompt"]}],
                tokenize=False,add_generation_prompt=True)
            chunks=[];last=None
            for response in stream_generate(model,tok,prompt=prompt,
                   max_tokens=max_tokens,sampler=make_sampler(temp=0.0)):
                chunks.append(response.text)
                last=response
            if last is None: raise RuntimeError(f"Empty generation on {row['key']}")
            finish=last.finish_reason or "not_reported"
            if finish=="length": capped+=1
            rec={"key":row["key"],"prompt":row["prompt"],
                 "response":"".join(chunks),
                 "generated_tokens":last.generation_tokens,"finish_reason":finish,
                 "prompt_tokens":last.prompt_tokens}
            f.write(json.dumps(rec,ensure_ascii=False)+"\n")
            f.flush()
            if (ix+1)%8==0 or ix==0:
                print(key,f"{ix+1}/{len(rows)}","capped",capped,"elapsed_s",round(time.monotonic()-start,1),
                      "last_finish",finish,"last_gen_tokens",last.generation_tokens,flush=True)
    del model,tok
    mx.clear_cache()
    return path,model_hash,capped,round(time.monotonic()-start,2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",default="ibm,liquid")
    p.add_argument("--limit",type=int,default=24,help="0 means all 541 official prompts")
    p.add_argument("--seed",type=int,default=1996)
    p.add_argument("--max-tokens",type=int,default=640)
    p.add_argument("--output-root",type=Path,required=True)
    p.add_argument("--score-only",action="store_true",
                   help="Score existing completed *.responses.jsonl without generating")
    args=p.parse_args()
    if args.max_tokens<1 or args.max_tokens>4096: p.error("unsafe max_tokens")
    allrows=read_and_validate_source()
    selected=sample_rows(allrows,args.limit,args.seed)
    out=args.output_root
    if args.score_only:
        if not out.is_dir(): raise FileNotFoundError(out)
    else:
        if out.exists(): raise FileExistsError(out)
        if not out.parent.is_dir(): raise FileNotFoundError(out.parent)
        out.mkdir(mode=0o700)
    input_path=out/"input_data.jsonl"
    if not args.score_only:
        with input_path.open("x") as f:
            for row in selected: f.write(json.dumps(row,ensure_ascii=False)+"\n")
    elif not input_path.is_file() or sha(input_path)=="":
        raise RuntimeError("missing selected prompt file")
    if args.score_only:
        present=[json.loads(z) for z in input_path.read_text().splitlines() if z.strip()]
        if [z["key"] for z in present]!=[z["key"] for z in selected]:
            raise RuntimeError("score-only selection differs from captured source")
    previous={}
    if args.score_only and (out/"manifest.json").is_file():
        previous=json.loads((out/"manifest.json").read_text())
        if previous["selection_file_sha256"]!=sha(input_path) or previous["max_tokens"]!=args.max_tokens:
            raise RuntimeError("score-only provenance differs from existing manifest")
    manifest={"schema":"tensor64-official-ifeval-pinned-scorer-v1",
              "upstream_commit":UPSTREAM_SHA,"upstream_sha256":SOURCE_SHA,
              "upstream_prompt_count":len(allrows),"selected_count":len(selected),
              "selection_seed":args.seed,"selection_limit":args.limit,
              "selection_file_sha256":sha(input_path),
              "max_tokens":args.max_tokens,"decoding":"greedy temp=0, model native chat template, no sampling",
              "score":"Unmodified Google Research IFEval exact evaluation_main, strict AND loose",
              "benchmark_status":"FULL_OFFICIAL_DATA_PUBLISHER_PROTOCOL_NOT_GUARANTEED"
               if len(selected)==541 else "OFFICIAL_SCORER_SUBSET_NOT_COMPARABLE_TO_VENDOR",
              "models":dict(previous.get("models",{}))}
    for key in args.models.split(","):
        if key=="mamba": raise ValueError("mamba base has no official chat template")
        if key not in MODEL_PATHS: raise ValueError(key)
        if args.score_only:
            f=out/(key+".responses.jsonl")
            if not f.is_file():raise FileNotFoundError(f)
            response_rows=[json.loads(z) for z in f.read_text().splitlines() if z.strip()]
            if [r["key"] for r in response_rows]!=[r["key"] for r in selected]:
                raise ValueError("response file mismatch on keys")
            model_sha=sha(MODEL_PATHS[key]/"model.safetensors")
            capped=sum(r.get("finish_reason")=="length" for r in response_rows)
            duration=previous.get("models",{}).get(key,{}).get("generation_seconds")
        else:
            f,model_sha,capped,duration=generate_model(key,selected,out,args.max_tokens)
        score=score_with_official_google(input_path,f,out/(key+".official"))
        manifest["models"][key]={
            "repo":PINS[key][0],"revision":PINS[key][1],"checkpoint_sha256":model_sha,
            "generations_sha256":sha(f),"capped":capped,"generation_seconds":duration,
            "score":score,
        }
        (out/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
        print(key,"SCORED",json.dumps(score),flush=True)
    print("COMPLETED",out,flush=True)


if __name__=="__main__":main()

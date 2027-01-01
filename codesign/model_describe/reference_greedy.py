#!/usr/bin/env python3
"""Produce greedy reference words and per-step top-1/top-2 gaps with llama.cpp.

Compiles the sibling greedy_ref.cpp against an official llama.cpp tree and runs
on CPU only.  No model name is hardcoded; prompts contain the exact formatted
prompt text in the model's chat format.

Usage:
    reference_greedy.py --llama ~/llama.cpp --model MODEL.gguf \
        --prompts prompts.json --out replies.json --stop-ids 1,7 \
        [--steps 10] [--threads 4] [--build-dir DIR]

prompts.json: [{"id": "P1", "prompt": "<exact chat-formatted prompt text>"}, ...]
"""

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def compile_runner(llama, build_dir):
    os.makedirs(build_dir, exist_ok=True)
    exe = os.path.join(build_dir, "greedy_ref")
    src = os.path.join(HERE, "greedy_ref.cpp")
    lib = os.path.join(llama, "build", "bin")
    cmd1 = [
        "g++", "-std=c++17", "-O3", "-Wall", "-Wno-deprecated-declarations",
        "-I" + os.path.join(llama, "include"),
        "-I" + os.path.join(llama, "ggml", "include"),
        src, "-c", "-o", exe + ".o",
    ]
    subprocess.run(cmd1, check=True)
    cmd2 = [
        "g++", exe + ".o", "-L" + lib, "-Wl,-rpath," + lib,
        "-lllama", "-lggml", "-lggml-base", "-o", exe,
    ]
    subprocess.run(cmd2, check=True)
    return exe


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--llama", required=True, help="llama.cpp checkout directory")
    ap.add_argument("--model", required=True, help="GGUF model file")
    ap.add_argument("--prompts", required=True, help="prompts JSON file")
    ap.add_argument("--out", required=True, help="output JSON file")
    ap.add_argument("--stop-ids", required=True, help="comma-separated stop token ids")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--build-dir", default=None)
    args = ap.parse_args(argv)

    build_dir = args.build_dir or os.path.join(os.path.dirname(os.path.abspath(args.out)), "build")
    exe = compile_runner(args.llama, build_dir)

    with open(args.prompts, "r", encoding="utf-8") as handle:
        prompts = json.load(handle)

    stdin_lines = []
    for item in prompts:
        pid = item["id"]
        prompt = item["prompt"]
        stdin_lines.append(pid + "\t" + prompt.encode("utf-8").hex())
    stdin_text = "\n".join(stdin_lines) + "\n"

    llama_rev = subprocess.check_output(
        ["git", "-C", args.llama, "rev-parse", "HEAD"], text=True
    ).strip()
    zhash = subprocess.check_output(["zhash", args.model], text=True).split()[0]

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(args.threads))
    proc = subprocess.run(
        [exe, args.model, args.stop_ids, str(args.threads), str(args.steps)],
        input=stdin_text, text=True, capture_output=True, env=env, check=True,
    )

    prompt_rows = {}
    step_rows = {}
    for line in proc.stdout.splitlines():
        fields = line.split("\t")
        if fields[0] == "PROMPT":
            pid = fields[1]
            ids = [int(x) for x in fields[3].split(",")] if fields[3] else []
            prompt_rows[pid] = {"prompt_ids": ids, "n_prompt_tokens": int(fields[2])}
        elif fields[0] == "STEP":
            pid = fields[1]
            step = int(fields[2])
            row = {
                "step": step,
                "token_id": int(fields[3]),
                "top1_id": int(fields[4]),
                "top1_logit": float(fields[5]),
                "top2_id": int(fields[6]),
                "top2_logit": float(fields[7]),
                "gap_logit": float(fields[8]),
                "prob1": float(fields[9]),
                "prob2": float(fields[10]),
                "gap_prob": float(fields[11]),
                "is_stop": bool(int(fields[12])),
            }
            step_rows.setdefault(pid, []).append(row)
        else:
            raise SystemExit("unexpected runner output: " + line)

    results = []
    for item in prompts:
        pid = item["id"]
        if pid not in prompt_rows:
            raise SystemExit("missing prompt output for " + pid)
        st = step_rows.get(pid, [])
        if len(st) != args.steps:
            raise SystemExit("wrong step count for %s: %d" % (pid, len(st)))
        results.append(
            {
                "id": pid,
                "prompt": item["prompt"],
                "question": item.get("question"),
                "prompt_ids": prompt_rows[pid]["prompt_ids"],
                "reply_ids": [row["token_id"] for row in st],
                "steps": st,
                "stop_ids_in_reply": [i for i, row in enumerate(st) if row["is_stop"]],
            }
        )

    document = {
        "llama_cpp_commit": llama_rev,
        "model": args.model,
        "model_zhash": zhash,
        "cpu_only": True,
        "threads": args.threads,
        "steps": args.steps,
        "stop_ids": [int(x) for x in args.stop_ids.split(",") if x],
        "prompts": results,
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main(sys.argv[1:])

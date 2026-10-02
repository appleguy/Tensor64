#!/usr/bin/env python3
"""Greedy MLX reference generations for any exported pack manifest (runtime sanity only).

Usage: reference_greedy_generate.py --model-dir <mlx ckpt> --manifest <pack manifest>
       --output <json> --eos 11 228 [--max-new 100]
"""
import argparse
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--eos", type=int, nargs="+", required=True)
    ap.add_argument("--max-new", type=int, default=100)
    args = ap.parse_args()
    model, tok = load(str(args.model_dir))
    manifest = json.loads(args.manifest.read_text())
    results = []
    for entry in manifest["prompts"]:
        ids = entry["token_ids"]
        out = []
        for token, _ in generate_step(mx.array(ids), model, max_tokens=args.max_new):
            token = int(token)
            out.append(token)
            if token in args.eos:
                break
        text = tok.decode([t for t in out if t not in args.eos])
        results.append({"prompt": entry["text"], "prompt_tokens": len(ids),
                        "generated_ids": out, "text": text})
        print(repr(entry["text"]), "->", repr(text[:150]), flush=True)
    args.output.write_text(json.dumps({"max_new": args.max_new, "results": results}, indent=1))


if __name__ == "__main__":
    main()

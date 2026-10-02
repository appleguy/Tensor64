#!/usr/bin/env python3
"""Greedy MLX reference generations for the pinned SmolLM2 g64 checkpoint.

Runs the same quantized checkpoint the N64 pack was exported from, on the prompts
stored in the pack manifest. Used only as a runtime sanity comparison for the
end-to-end N64 decoder (token IDs and text); it is not a layer-wise analysis.
"""
import argparse
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step

ROOT = Path("eval_outputs/open_checkpoints/smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=ROOT / "mlx-int4-group64")
    ap.add_argument("--manifest", type=Path, default=ROOT / "smollm2-g64-full.manifest.json")
    ap.add_argument("--output", type=Path, default=ROOT / "smollm2-g64-mlx-greedy-reference.json")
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
            if token in (0, 2):
                break
        text = tok.decode([t for t in out if t not in (0, 2)])
        results.append({"prompt": entry["text"], "prompt_tokens": len(ids),
                        "generated_ids": out, "text": text})
        print(repr(entry["text"]), "->", repr(text[:120]), flush=True)
    args.output.write_text(json.dumps({"max_new": args.max_new, "results": results}, indent=1))


if __name__ == "__main__":
    main()

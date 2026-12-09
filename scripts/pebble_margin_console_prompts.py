#!/usr/bin/env python3
"""Per-position FP32 margins on the console demo's five prompts.

Why: the physical console and the host model agree on 141/160 demo tokens but
differ on prompt 2 positions 13..31 (deterministic across two runs). To judge
whether that is a near-tie inside the fixed-point error or a confident flip,
this prints the FP32 top-1 id and top-1/top-2 margin at every generated
position of the exact prompts the demo ROM uses.

HOST evidence only (FP32 torch reference on the pinned checkpoint).

Usage:
  python3 pebble_margin_console_prompts.py --snap DIR --out RESULT.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROMPTS = [
    "Once upon a time there was a small",
    "The little robot looked up at the stars and",
    "She opened the door and saw",
    "My favorite thing about summer is",
    "The old lighthouse keeper",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", type=Path, required=True)
    ap.add_argument("--probe-dir", type=Path, required=True)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--gen", type=int, default=32)
    a = ap.parse_args()

    t0 = time.monotonic()
    for p in reversed((a.probe_dir, a.src, a.probe_dir.parent,
                       Path(__file__).resolve().parent)):
        sys.path.insert(0, str(p))
    import numpy as np
    import torch
    import pebble25_mixed_quant as ex
    import pebble25_mixed_alloc_probe as mp
    torch.set_num_threads(4)

    ex.SNAP = a.snap
    model, tok, _cfg = ex.model_load()
    params = ex.matrices(model)
    names = list(params)
    orig = {n: p.detach().float().clone() for n, p in params.items()}
    full32 = {n: 32 for n in names}

    out = {"schema": "t64.pebble25.console_prompt_margins.v1",
           "gen": a.gen, "prompts": [], "evidence_class": "HOST (FP32 torch)"}
    for pi, text in enumerate(PROMPTS):
        run = mp.greedy_decode(model, tok, text, params, orig, {}, a.gen)
        case = {"input_tokens": torch.tensor([run["ids"] + run["tokens"]],
                                             dtype=torch.long),
                "start_index": len(run["ids"]) - 1}
        rows = mp.aligned_rows(model, [case], params, orig, {}, full32)[0]
        rec = {"prompt": text, "input_ids": [int(x) for x in run["ids"]],
               "gen_ids": [int(x) for x in run["tokens"]], "positions": []}
        for s in range(min(a.gen, len(rows))):
            r = np.asarray(rows[s], dtype=np.float64)
            order = np.argsort(r)
            rec["positions"].append({
                "pos": s,
                "top1": int(order[-1]),
                "margin": round(float(r[order[-1]] - r[order[-2]]), 6)})
        out["prompts"].append(rec)
        print(f"[{pi}] {text!r}: gen {rec['gen_ids'][:8]}... "
              f"({time.monotonic() - t0:.1f} s)", flush=True)

    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({p["prompt"]: [q["margin"] for q in p["positions"][:16]]
                      for p in out["prompts"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Emit a queue --append-jobs wave for MATCHED SFT arms: same base checkpoint, same steps (=> same trained positions),
same optimizer/LR/seed (fixed by the queue's sft_command); ONLY the SFT corpus differs.  Each arm is followed by the
queue's automatic standard 48x128 eval and an explicit sampled-decoding 48x128 eval; use `--with-factual-eval` on append for the
factual-likelihood evals.  Scorecard dimensions are reported separately afterwards (factuality / instruction following /
response efficiency via eval_response_efficiency_v1.py / N64 performance).

Arm spec: ID=default            -> pinned SFT v5 (queue default corpus)
          ID=DATA_DIR:SHA256    -> compiled corpus under T:\\z-scratch\\t64q1\\DATA_DIR with pinned manifest SHA
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def build(base: str, steps: int, arms: list[str], note: str) -> list[dict]:
    out = []
    for spec in arms:
        jid, rest = spec.split("=", 1)
        sft = {"base": base, "steps": steps}
        if rest != "default":
            d, sha = rest.split(":", 1)
            sft.update(data_dir=d, data_manifest_sha256=sha)
        out.append({"id": jid, "sft": sft, "description": f"{note} | arm {jid}: base {base}, {steps} steps x 131072 positions, corpus "
                    + ("SFT v5 (existing)" if rest == "default" else rest)})
        out.append({"id": jid + "_eval_sampled", "eval_variant": {"of": jid, "decoding": "sampled"},
                    "description": f"locked 48x128 of {jid} final, sampled decoding (temperature 0.7, top-p 0.9, repetition penalty 1.1)"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--note", default="Lane M matched SFT")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.write_text(json.dumps(build(a.base, a.steps, a.arm, a.note), indent=1) + "\n")


if __name__ == "__main__":
    main()

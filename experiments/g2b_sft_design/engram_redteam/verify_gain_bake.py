#!/usr/bin/env python3
"""Compare post-gate gain 0.75 and in-memory v_proj weight scaling under q15 QAT.

No files/training checkpoint are modified. This is NOT N64 integer parity.
"""
from __future__ import annotations

import argparse
import json
import time
import types
from pathlib import Path

import torch

from experiments.t64_quality.t64cs_hybrid import build_model
from experiments.t64_quality.qat_bits_v1 import apply_qat_bits


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("checkpoint", "prepared", "output"):
        ap.add_argument("--" + name, type=Path, required=True)
    a = ap.parse_args()
    t0 = time.monotonic()
    torch.set_num_threads(12)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    apply_qat_bits(int(ck.get("qat_bits", 4)))
    model = build_model(ck["arch_config"]).to("cpu")
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    model.set_qat_scale("q15")
    model.enable_qat(True)
    model.moe_dispatch = "static"
    for block in model.blocks:
        if block.experts is not None:
            block.experts.dispatch_mode = "static"
    del ck
    prepared = json.loads(a.prepared.read_text())
    selected = [prepared["heldout200"][i] for i in (0, 14, 87, 199)] + [
        prepared["dclm_dev_eval"][i] for i in (0, 11, 27, 47)]
    original = model.engram.forward
    weight = model.engram.v_proj.weight
    raw = []
    postgain = []
    baked = []
    for rec in selected:
        ids = torch.tensor([rec["ids"]], dtype=torch.long)
        left = torch.full((1, 2), 3, dtype=torch.long)
        normal = model(ids, left_ctx=left)[0].float()
        def wrapped(module, x, *args, **kwargs):
            y, g = original(x, *args, **kwargs)
            return x + 0.75 * (y - x), g
        model.engram.forward = types.MethodType(wrapped, model.engram)
        post = model(ids, left_ctx=left)[0].float()
        model.engram.forward = original
        with torch.no_grad():
            weight.mul_(0.75)
        baked_logits = model(ids, left_ctx=left)[0].float()
        with torch.no_grad():
            weight.div_(0.75)
        raw.append(normal)
        postgain.append(post)
        baked.append(baked_logits)
        print(rec["id"],"post-vs-baked max_delta",
              float((post-baked_logits).abs().max()),flush=True)
    max_delta = max(float((p-b).abs().max()) for p,b in zip(postgain,baked))
    mean_delta = sum(float((p-b).abs().mean()) for p,b in zip(postgain,baked)) / len(baked)
    min_effect = min(float((p-r).abs().mean()) for p,r in zip(postgain,raw))
    result = dict(schema="engram-gain-bake-q15-v1", cases=len(selected),
                  max_abs_logit_delta_post_vs_baked=max_delta,
                  mean_abs_logit_delta_post_vs_baked=mean_delta,
                  min_mean_effect_vs_original=min_effect,
                  note="In-memory fake-QAT only; integer export + SC64 parity still required.",
                  runtime_seconds=round(time.monotonic()-t0,2))
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print("RESULT",json.dumps(result),flush=True)


if __name__ == "__main__":
    main()

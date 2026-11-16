#!/usr/bin/env python3
"""CPU Q15 what-if test: a single post-gate Engram value scale.

Changing post-gate gain here is diagnostic only. Any deployed fix must be
folded into the INT4 value projection, re-exported and parity-tested.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import types
from pathlib import Path

import torch

from experiments.g2b_sft_design.engram_redteam.contribution_probe import aggregate, gather_scores
from experiments.t64_quality.t64cs_hybrid import build_model

PAD = 3


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("checkpoint", "prepared", "baseline", "output"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument("--scales", default="0.50,0.75,1.25,1.50")
    ap.add_argument("--heldout-count", type=int, default=200)
    ap.add_argument("--dev-count", type=int, default=48)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    times = time.monotonic()
    ck = torch.load(a.checkpoint, mmap=True, weights_only=False, map_location="cpu")
    assert ck["tokens_seen"] == 2870476800
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
    apply_qat_bits(int(ck.get("qat_bits", 4)))
    model = build_model(ck["arch_config"]).to("cpu")
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    model.enable_qat(True)
    model.set_qat_scale(ck.get("qat_scale", "q15"))
    model.moe_dispatch = "static"
    for block in model.blocks:
        if block.experts is not None:
            block.experts.dispatch_mode = "static"
    del ck
    print("Loaded q15 checkpoint:",round(time.monotonic()-times,2),"seconds",flush=True)
    prep = json.loads(a.prepared.read_text())
    base = json.loads(a.baseline.read_text())
    jobs = {
        "heldout200_subset": prep["heldout200"][:a.heldout_count],
        "dclm_dev_subset": prep["dclm_dev_eval"][:a.dev_count],
    }
    original = model.engram.forward
    factor = [1.0]

    def wrapped(module, x, *args, **kwargs):
        result, gate = original(x, *args, **kwargs)
        return x + factor[0] * (result - x), gate

    model.engram.forward = types.MethodType(wrapped, model.engram)
    data = dict(schema="engram-gain-diagnostic-v1", bit_exact=False,
                has_new_runtime_multiply=True,
                scales=[float(v) for v in a.scales.split(",")],
                datasets={}, caveat="Diagnostics only: gains are post-QAT projection, not a deployed INT4+Q15 scale.")
    for dataset, records in jobs.items():
        records = sorted(records, key=lambda r: len(r["ids"]))
        out = {}
        ref = {row["id"]: row for row in base["datasets"][dataset]["full"]["per_item"]}
        for factor[0] in data["scales"]:
            scores = []
            for st in range(0, len(records), a.batch):
                batch = records[st:st + a.batch]
                mx = max(len(r["ids"]) for r in batch)
                ids = torch.tensor([r["ids"] + [PAD] * (mx - len(r["ids"])) for r in batch],
                                   dtype=torch.long)
                left = torch.full((len(batch), 2), PAD, dtype=torch.long)
                logits = model(ids, left_ctx=left)[0]
                scores.extend(gather_scores(logits, batch))
                if (st // a.batch) % 10 == 0:
                    print(dataset,"gain",factor[0],min(len(records),st+a.batch),"/",len(records),flush=True)
            v = aggregate(scores)
            paired = [
                r["answer_nats"] / r["answer_tokens"] -
                ref[r["id"]]["answer_nats"] / ref[r["id"]]["answer_tokens"]
                for r in scores
            ]
            v.update(delta_item_nll_vs_gain1=statistics.mean(paired),
                     improved_items=sum(d < 0 for d in paired),
                     per_item=scores)
            out[str(factor[0])] = v
            print(dataset,"gain",factor[0],"NLL",round(v["mean_item_nll"],4),
                  "delta",round(v["delta_item_nll_vs_gain1"],4),
                  "improved",v["improved_items"],"/",len(paired),flush=True)
        data["datasets"][dataset] = out
        a.output.write_text(json.dumps(data,indent=2)+"\n")
    data["runtime_seconds"] = round(time.monotonic() - times, 2)
    a.output.write_text(json.dumps(data,indent=2)+"\n")
    print("RESULT",str(a.output),"seconds",data["runtime_seconds"],flush=True)


if __name__ == "__main__":
    main()

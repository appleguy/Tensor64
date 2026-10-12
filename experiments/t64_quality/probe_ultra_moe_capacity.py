#!/usr/bin/env python3
"""Read-only CPU MoE capacity sensitivity on private frozen canary checkpoints.

Single exact pinned FineWeb minibatch reused across capacities. Inference
uses uncapped expert dispatch while training uses per-expert capacity. This
measures routing on one batch, NOT model quality or representative drop rate.
"""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.ultra_architecture_sweep import DEFAULT_QUEUE, DEFAULT_ROOT, sha

ARMS = ("M1_moe_top1_shared", "M2_moe_top2_shared",
        "M3_moe_top2_routetied", "H1_engram_moe_top1")
CAPS = (1.5, 2.0, 3.0, 4.0)


def probe_one(root: Path, arm: str, x: torch.Tensor, left: torch.Tensor):
    p = root / ("canary_" + arm)
    receipt = json.loads((p / "training_launch_receipt.json").read_text())
    if receipt.get("status") != "FINISHED_EXIT_0" or receipt.get("exit_code") != 0:
        raise RuntimeError("canary checkpoint not completed: " + arm)
    final = p / "final.pt"
    if final.is_symlink() or sha(final) != receipt.get("final.pt_sha256"):
        raise RuntimeError("canary checkpoint digest mismatch: " + arm)
    ck = torch.load(final, map_location="cpu", weights_only=True)
    cfg = T64CSConfig(**ck["arch_config"])
    if not cfg.use_moe:
        raise RuntimeError("not MoE")
    torch.manual_seed(1996)
    model = T64CSHybrid(cfg)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.enable_qat(False)
    model.train()
    out = []
    with torch.no_grad():
        for cap in CAPS:
            model.cfg.capacity_factor = cap
            t0 = time.perf_counter()
            logits, aux = model(x, left_ctx=left)
            stat = dict(model.last_stats)
            assert torch.isfinite(logits).all() and torch.isfinite(aux)
            out.append({
                "capacity_factor": cap,
                "train_expert_capacity_per_layer": math.ceil(cap * x.numel() * cfg.top_k / cfg.num_experts),
                "training_expert_drop_fraction": stat["expert_drop_frac"],
                "router_balance": stat["router_balance"],
                "engram_gate_mean": stat.get("engram_gate_mean"),
                "forward_wall_s": round(time.perf_counter() - t0, 4)
            })
        model.eval()
        model.cfg.capacity_factor = CAPS[0]
        logits, _ = model(x, left_ctx=left)
        eval_drop = model.last_stats["expert_drop_frac"]
        if eval_drop != 0 or not torch.isfinite(logits).all():
            raise RuntimeError("no-capacity inference mismatch: " + arm)
    return {
        "arm": arm, "checkpoint_step": ck["step"],
        "checkpoint_tokens_seen": ck["tokens_seen"],
        "top_k": cfg.top_k, "route_mode": cfg.route_mode,
        "engram": cfg.use_engram, "capacity_results": out,
        "eval_mode_capacity_drop_fraction": eval_drop,
        "warning": "one minibatch, QAT disabled, no optimizer, dropout/capacity observations are not a quality comparison",
    }


def build_batch(queue: Path, *, batch: int, seq: int):
    if batch > 16 or seq > 256 or batch < 1 or seq < 16:
        raise ValueError("batch or seq size exceeds bounded read-only probe")
    q = json.loads(queue.read_text())
    src_path = Path(q["jobs"][0]["trainer_argv"][q["jobs"][0]["trainer_argv"].index("--data-dir") + 1]) / "train_fineweb.bin"
    if src_path.is_symlink() or sha(src_path) != q["source_data_pins"]["train_fineweb.bin"]["sha256"]:
        raise ValueError("frozen source hash mismatch")
    arr = np.memmap(src_path, dtype=np.uint16, mode="r")
    generator = np.random.default_rng(1996)
    offs = generator.integers(2, len(arr) - seq - 1, size=batch)
    chunks = np.stack([arr[o-2:o+seq+1].astype(np.int64) for o in offs])
    return torch.from_numpy(chunks[:, 2:-1].copy()), torch.from_numpy(chunks[:, :2].copy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    args = ap.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise SystemExit("create-only probe output exists")
    torch.set_num_threads(4)
    x, left = build_batch(args.queue, batch=args.batch, seq=args.seq)
    res = {
        "schema": "t64-moe-capacity-frozen-canary-probe-v1",
        "queue_sha256": sha(args.queue), "device": "cpu", "batch": args.batch,
        "sequence_length": args.seq, "inputs_private_token_only": True,
        "model_weights_modified": False, "checkpoint_files_modified": False,
        "jobs": [],
        "quality_winner_certified": False,
        "private_research_only": True
    }
    for arm in args.arms:
        t0 = time.perf_counter()
        print("START", arm, flush=True)
        row = probe_one(args.root, arm, x, left)
        res["jobs"].append(row)
        print("DONE", arm, [(v["capacity_factor"], round(v["training_expert_drop_fraction"], 4))
                            for v in row["capacity_results"]],
              "sec", round(time.perf_counter() - t0, 2), flush=True)
    with args.output.open("x") as f:
        json.dump(res, f, indent=2, sort_keys=True); f.write("\n")


if __name__ == "__main__":
    main()

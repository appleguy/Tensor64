#!/usr/bin/env python3
"""Private read-only Engram on/off causal ablation with identical checkpoints.

Compare on/off logits and next-token loss on same frozen legacy FineWeb
validation minibatch. This is a within-model sensitivity probe, *not* a clean
heldout quality evaluation or proof of deployment benefit.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.ultra_architecture_sweep import DEFAULT_QUEUE, DEFAULT_ROOT, sha

ARMS = ("E1_engram_shared", "H1_engram_moe_top1", "F1_hybrid_top1_cap15_control", "F2_hybrid_top1_cap3")
DEFAULT_ARMS = ("E1_engram_shared", "H1_engram_moe_top1")


def prepare_batch(queue: Path, *, batch: int, seq: int, seed: int = 1996):
    if batch < 1 or batch > 8 or seq < 16 or seq > 256:
        raise ValueError("bounded eval requires 1..8 batches and 16..256 seq")
    q = json.loads(queue.read_text())
    argv = q["jobs"][0]["trainer_argv"]
    val = Path(argv[argv.index("--data-dir") + 1]) / "val_fineweb.bin"
    pin = q["source_data_pins"][val.name]
    if val.is_symlink() or not val.is_file() or sha(val) != pin["sha256"]:
        raise ValueError("original validation bytes do not match source pins")
    data = np.memmap(val, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed)
    starts = rng.integers(2, len(data) - seq - 1, size=batch)
    samples = np.stack([data[o-2:o+seq+1].astype(np.int64) for o in starts])
    x = torch.from_numpy(samples[:,2:-1].copy())
    y = torch.from_numpy(samples[:,3:].copy())
    left = torch.from_numpy(samples[:,:2].copy())
    return x,y,left


def evaluate_arm(root: Path, arm: str, x, y, left, *, phase="canary"):
    p = root / (phase + "_" + arm)
    receipt = json.loads((p / "training_launch_receipt.json").read_text())
    if receipt.get("status") != "FINISHED_EXIT_0" or receipt.get("exit_code") != 0:
        raise ValueError("not a finished valid private canary")
    final = p / "final.pt"
    if final.is_symlink() or sha(final) != receipt.get("final.pt_sha256"):
        raise ValueError("checkpoint hash verification failed")
    ck = torch.load(final, map_location="cpu", weights_only=True)
    cfg = T64CSConfig(**ck["arch_config"])
    if not cfg.use_engram:
        raise ValueError("checkpoint does not have Engram")
    m = T64CSHybrid(cfg)
    m.load_state_dict(ck["model_state_dict"], strict=True)
    m.eval()
    m.enable_qat(ck["qat_enabled"])
    with torch.no_grad():
        a, _ = m(x, left_ctx=left)
        on_gate = m.last_stats["engram_gate_mean"]
        # Only temporarily remove the memory injection; no weights are changed.
        engram = m.engram
        try:
            m.engram = None
            b, _ = m(x, left_ctx=left)
        finally:
            m.engram = engram
        nll_on = F.cross_entropy(a.float().reshape(-1,a.shape[-1]), y.reshape(-1)).item()
        nll_off = F.cross_entropy(b.float().reshape(-1,b.shape[-1]), y.reshape(-1)).item()
        diff = (a.float() - b.float()).abs().mean().item()
        if not all(np.isfinite(v) for v in (nll_on, nll_off, diff, on_gate)):
            raise RuntimeError("nonfinite loss/gate/difference")
    return {
        "arm": arm, "trained_steps": ck["step"], "QAT": ck["qat_enabled"],
        "engram_gate_mean": on_gate,
        "with_engram_nll": nll_on, "without_engram_nll": nll_off,
        "engram_benefit_nll_off_minus_on_positive_is_better": nll_off - nll_on,
        "mean_abs_logit_delta": diff,
        "private_checkpoints_unchanged": True,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--sample-seed", type=int, default=1996)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(DEFAULT_ARMS))
    ap.add_argument("--phase", choices=("canary", "study"), default="canary")
    args = ap.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise SystemExit("create-only output exists")
    torch.set_num_threads(4)
    x,y,left = prepare_batch(args.queue, batch=args.batch, seq=args.seq, seed=args.sample_seed)
    result = {
        "schema": "t64-engram-causal-ablation-v1",
        "queue_sha256": sha(args.queue),
        "device": "cpu", "QAT_mode": "as_saved_at_final_checkpoint", "phase":args.phase,
        "validation_type": "LEGACY_FINEWEB_NOT_INDEPENDENT_GOLD",
        "batch": args.batch, "seq": args.seq, "sample_seed": args.sample_seed,
        "model_release_authorized": False, "private_research_only": True,
        "quality_winner_certified": False, "comparison": []
    }
    for arm in args.arms:
        t0 = time.perf_counter()
        print("ENGRAM_ABLATE", arm, flush=True)
        entry = evaluate_arm(args.root, arm, x, y, left, phase=args.phase)
        result["comparison"].append(entry)
        print("DONE", arm, "on", round(entry["with_engram_nll"], 5),
              "off", round(entry["without_engram_nll"], 5),
              "off_minus_on", round(entry["engram_benefit_nll_off_minus_on_positive_is_better"], 5),
              "time_sec", round(time.perf_counter()-t0, 2), flush=True)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True);f.write("\n")


if __name__ == "__main__":
    main()

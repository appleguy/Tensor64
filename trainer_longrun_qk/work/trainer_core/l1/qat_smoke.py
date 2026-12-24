"""One measured QAT STE step on a pilot checkpoint and pilot rows (CPU).

The trainer entry point is batch oriented; this exercises the same pieces a
training step would: R1 forward with ``model.qat`` set, cross entropy on the
masked targets, backward through every STE quantizer, the finite-gradient
guard, and one optimizer update.  It is intentionally small so it fits on the
CPU-only export host.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .model import R1
from .qat import QAT
from .train import optimizers, train_step


def load_state(path: Path):
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tune", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", default="full", choices=("none", "w4", "full"))
    parser.add_argument("--rows", default=2, type=int)
    parser.add_argument("--tag", default="qat-smoke")
    args = parser.parse_args(argv)

    began = time.time()
    state = load_state(Path(args.checkpoint))
    refinement = int(state.get("identity", {}).get("refinement", 64))
    model = R1(refinement=refinement, gqa=True)
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    model.qat = QAT.mode(args.mode) if args.mode != "none" else None
    dense, sparse, params = optimizers(model)
    batch = np.asarray(np.load(args.tune)[:args.rows])
    before = None
    with torch.no_grad():
        logits, _ = model(torch.as_tensor(batch[:, 0]), torch.as_tensor(batch[:, 2]),
                          torch.as_tensor(batch[:, 3]))
        ce = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), torch.as_tensor(batch[:, 1]).flatten(), reduction="none")
        before = float((ce * torch.as_tensor(batch[:, 4]).flatten()).sum()
                       / torch.as_tensor(batch[:, 4]).sum())
    started = time.time()
    metrics = train_step(model, dense, sparse, params, batch, args.rows, 1,
                         torch.device("cpu"))
    elapsed = time.time() - started
    finite = all(torch.isfinite(param.grad).all() for param in params
                 if param.grad is not None)
    engram = model.engram.rows.weight.grad
    receipt = {
        "schema": "t64-l1-qat-smoke-v1",
        "checkpoint": str(args.checkpoint),
        "tune": str(args.tune),
        "mode": args.mode,
        "rows": int(batch.shape[0]),
        "context": int(batch.shape[2]),
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
        "device": "cpu",
        "ce_before": before,
        "ce_after": None,
        "metrics": metrics,
        "grads_finite": bool(finite),
        "engram_grad_nnz": int(engram.coalesce().values().numel()) if engram is not None else 0,
        "seconds": round(elapsed, 2),
        "total_seconds": round(time.time() - began, 1),
    }
    with torch.no_grad():
        logits, _ = model(torch.as_tensor(batch[:, 0]), torch.as_tensor(batch[:, 2]),
                          torch.as_tensor(batch[:, 3]))
        ce = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), torch.as_tensor(batch[:, 1]).flatten(), reduction="none")
        receipt["ce_after"] = float((ce * torch.as_tensor(batch[:, 4]).flatten()).sum()
                                    / torch.as_tensor(batch[:, 4]).sum())
    receipt["finite"] = bool(math.isfinite(receipt["ce_before"]) and
                             math.isfinite(receipt["ce_after"]) and finite)
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return receipt


if __name__ == "__main__":
    main()

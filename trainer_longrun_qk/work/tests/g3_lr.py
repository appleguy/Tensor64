"""G3: tiny CPU training, AdamW vs Muon and Muon LR multipliers."""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("tree")
p.add_argument("out")
a = p.parse_args()

os.environ.update({
    "T64_EXPERTS": "8", "T64_EXPERT_HIDDEN": "16", "T64_TOPK": "2",
    "T64_EXPERT_FORM": "hybrid", "T64_HYBRID_SHARED": "8", "T64_EXPERT_GAIN": "1.0",
    "T64_CONTEXT": "128", "T64_PASSES": "3", "T64_SHARED_FFN": "0",
})
sys.path.insert(0, a.tree)
torch.set_num_threads(int(os.environ.get("T64_THREADS", "12")))

from trainer_core.l1.model import R1  # noqa: E402
from trainer_core.l1.train import optimizers, train_step  # noqa: E402


def load_rows(count):
    path = "/home/tech/t64/expgrain/data-cut-bestfit/train.npy"
    if os.path.exists(path):
        data = np.load(path, mmap_mode="r")
        if data.shape[-1] == 128 and len(data) >= count:
            return np.array(data[:count])
    from trainer_core.l1.data import rows
    rng = np.random.default_rng(73)
    tokens = rng.integers(1, 2048, size=(count * 128 + 128,), dtype=np.int32)
    tokens[::64] = 0
    return rows(tokens, width=128)[:count]


ROWS = load_rows(60 * 8)
STEPS, BATCH_ROWS, MICRO, BASE_LR = 60, 8, 4, 3e-4
CONFIGS = [("adamw", 1.0), ("muon", 0.5), ("muon", 1.0), ("muon", 2.0)]
results = {}

for opt, mult in CONFIGS:
    os.environ["T64_OPT"] = opt
    lr = BASE_LR * mult
    torch.manual_seed(73)
    model = R1(refinement=64, gqa=True, grouped=True)
    dense, sparse, params = optimizers(model)
    muon_ids = set()
    if opt == "muon":
        for g in dense.muon.param_groups:
            for prm in g["params"]:
                muon_ids.add(id(prm))
    param_names = {id(prm): name for name, prm in model.named_parameters()}
    dense_name = "muon" if opt == "muon" else "adamw"
    losses, grads, seconds = [], [], []
    update_rms = {}
    for step in range(1, STEPS + 1):
        batch = np.ascontiguousarray(ROWS[(step - 1) * BATCH_ROWS: step * BATCH_ROWS])
        snap = None
        if step in (20, 40, 60):
            snap = {id(prm): prm.detach().clone() for prm in params}
        t0 = time.monotonic()
        metrics = train_step(model, dense, sparse, params, batch, MICRO, step,
                             torch.device("cpu"), lr=lr)
        seconds.append(time.monotonic() - t0)
        losses.append(float(metrics["loss"]))
        grads.append(float(metrics["grad_norm"]))
        if snap is not None:
            groups = {"muon": [], "adam": []}
            for _name, prm in model.named_parameters():
                if id(prm) not in snap:
                    continue
                delta = (prm.detach() - snap[id(prm)]).float()
                rms = float(delta.pow(2).mean().sqrt())
                key = "muon" if id(prm) in muon_ids else "adam"
                groups[key].append({"name": _name, "shape": list(prm.shape),
                                    "rms": rms, "rms_over_lr": rms / lr})
            summary = {}
            for key, rows in groups.items():
                if rows:
                    total = sum(r["rms"] ** 2 for r in rows) / len(rows)
                    summary[key] = {
                        "count": len(rows),
                        "rms": total ** 0.5,
                        "rms_over_lr": total ** 0.5 / lr,
                        "per_param_rms_over_lr_min": min(r["rms_over_lr"] for r in rows),
                        "per_param_rms_over_lr_max": max(r["rms_over_lr"] for r in rows),
                    }
            update_rms[str(step)] = summary
    key = f"{opt}x{mult:g}"
    results[key] = {
        "opt": opt, "lr_multiplier": mult, "lr": lr,
        "loss_20": losses[19], "loss_40": losses[39], "loss_60": losses[59],
        "losses": losses, "grad_norms": grads,
        "loss_decreased": losses[59] < losses[0],
        "update_rms": update_rms,
        "seconds_total": sum(seconds),
    }
    print(json.dumps({"config": key, "lr": lr, "loss_20": losses[19],
                      "loss_40": losses[39], "loss_60": losses[59],
                      "step1": losses[0], "decreased": losses[59] < losses[0],
                      "update_rms_step60": update_rms.get("60")}), flush=True)
    del model, dense, sparse, params
    gc.collect()
    os.environ.pop("T64_OPT", None)

with open(a.out, "w") as f:
    json.dump({"steps": STEPS, "batch_rows": BATCH_ROWS, "micro": MICRO,
               "base_lr": BASE_LR, "seed": 73, "configs": results}, f, indent=2)

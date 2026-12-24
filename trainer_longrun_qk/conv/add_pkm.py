"""Add the learned product-key lookup to an N1 Lightning checkpoint: add_pkm.py IN.ckpt OUT.ckpt --l1 PATCHED/trainer_core/l1

Run with the child's T64_PKM* variables set (the same ones the trainer will get). New state_dict entries are
model.pkm.*: values zero, so outputs do not change; keys and query drawn with a fixed seed by the module's own init.
Optimizer state: the two new parameter groups go to the end of AdamW (keys and query, then values) with no saved
state, as pkm_optimizer_groups builds them. Muon and RowAdam are untouched.
checkpoint["n1"]["identity"] is left alone for the caller's lineage step.
Author: tensor64-engram (Claude Sonnet 5.6), session 01QMN4wbBYWEmHxxRqcNkhRG.
"""
import argparse
import os
import sys
from importlib import import_module
from pathlib import Path

import torch


def add(c, l1, seed=2):
    l1 = Path(l1).resolve()
    sys.path.insert(0, str(l1.parent))
    RF = import_module(l1.name + ".recipe_flags")
    pkm = import_module(l1.name + ".pkm")
    assert RF.PKM, "set T64_PKM"
    sd = c["state_dict"]
    assert not any(k.startswith("model.pkm.") for k in sd), "checkpoint already has the lookup"
    width = sd["model.embedding.weight"].shape[1]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        module = pkm.PKM(width)
    for name, tensor in module.state_dict().items():
        sd["model.pkm." + name] = tensor.detach().clone()
    adamw = [o for o in c["optimizer_states"] if "betas" in o["param_groups"][0]]
    assert len(adamw) == 1 and len(adamw[0]["param_groups"]) == 2, "expected one AdamW with two groups"
    groups = adamw[0]["param_groups"]
    top = max(i for g in groups for i in g["params"])
    count = sum(1 for _ in module.parameters())
    ids = list(range(top + 1, top + 1 + count))
    template = {k: v for k, v in groups[1].items() if k != "params"}
    groups.append({**template, "params": ids[:-1], "weight_decay": 0, "lr_mult": RF.PKM_KEY_MULT})
    groups.append({**template, "params": ids[-1:], "weight_decay": 0, "lr_mult": RF.PKM_VALUE_MULT})
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--l1", required=True, help="patched trainer_core/l1 directory")
    a = ap.parse_args()
    assert not os.path.exists(a.dst), "output exists"
    c = add(torch.load(a.src, map_location="cpu", mmap=True, weights_only=False), a.l1)
    torch.save(c, a.dst + ".tmp")
    os.replace(a.dst + ".tmp", a.dst)
    new = {k: tuple(v.shape) for k, v in c["state_dict"].items() if k.startswith("model.pkm.")}
    print(f"wrote {a.dst}: {new}")


if __name__ == "__main__":
    main()

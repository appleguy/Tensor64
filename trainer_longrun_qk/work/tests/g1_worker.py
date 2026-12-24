"""G1 worker: run a 6-step tiny CPU training run with T64_OPT unset."""
import argparse
import gc
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("tree")
p.add_argument("out_prefix")
a = p.parse_args()

os.environ.update({
    "T64_EXPERTS": "8", "T64_EXPERT_HIDDEN": "16", "T64_TOPK": "2",
    "T64_EXPERT_FORM": "hybrid", "T64_HYBRID_SHARED": "8", "T64_EXPERT_GAIN": "1.0",
    "T64_CONTEXT": "128", "T64_PASSES": "3", "T64_SHARED_FFN": "0",
})
os.environ.pop("T64_OPT", None)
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


def model_hash(model):
    h = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state):
        t = state[name].detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


rows = load_rows(6 * 8)
torch.manual_seed(73)
model = R1(refinement=64, gqa=True, grouped=True)
dense, sparse, params = optimizers(model)
losses, norms, hashes = [], [], []
started = time.monotonic()
for step in range(1, 7):
    batch = np.ascontiguousarray(rows[(step - 1) * 8: step * 8])
    metrics = train_step(model, dense, sparse, params, batch, 4, step,
                         torch.device("cpu"))
    losses.append(float(metrics["loss"]))
    norms.append(float(metrics["grad_norm"]))
    hashes.append(model_hash(model))
elapsed = time.monotonic() - started
result = {"tree": a.tree, "losses": losses, "grad_norms": norms,
          "lr": [float(metrics["lr"])], "param_hashes": hashes, "elapsed_s": elapsed}
with open(a.out_prefix + ".json", "w") as f:
    json.dump(result, f, indent=2)
torch.save({"model": model.state_dict(), "dense": dense.state_dict(),
            "sparse": sparse.state_dict()}, a.out_prefix + ".pt")
print(json.dumps(result))

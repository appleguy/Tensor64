"""Tiny CPU worker for lane J flag checks (one process per run)."""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("tree")
p.add_argument("out")
p.add_argument("--steps", type=int, default=4)
p.add_argument("--rows", type=int, default=8)
p.add_argument("--micro", type=int, default=4)
p.add_argument("--lr", type=float, default=None)
p.add_argument("--schedule-json", default=None)
p.add_argument("--hash", choices=("none", "final", "all"), default="final")
p.add_argument("--threads", type=int, default=8)
a = p.parse_args()

os.environ.update({
    "T64_EXPERTS": "8", "T64_EXPERT_HIDDEN": "16", "T64_TOPK": "2",
    "T64_EXPERT_FORM": "hybrid", "T64_HYBRID_SHARED": "8", "T64_EXPERT_GAIN": "1.0",
    "T64_CONTEXT": "128", "T64_PASSES": "3", "T64_SHARED_FFN": "0",
})
sys.path.insert(0, a.tree)
torch.set_num_threads(a.threads)

try:
    from trainer_core.l1 import recipe_flags as RF  # noqa: E402
except ImportError:  # old tree (work-n1m) has no recipe_flags module
    class RF:
        @staticmethod
        def identity_fields():
            return {}
from trainer_core.l1.data import rows as pack_rows  # noqa: E402
from trainer_core.l1.model import R1  # noqa: E402
from trainer_core.l1.schedule import learning_rate, normalize as normalize_schedule  # noqa: E402
from trainer_core.l1.train import optimizers, train_step  # noqa: E402


def load_rows(count):
    rng = np.random.default_rng(73)
    tokens = rng.integers(1, 2048, size=(count * 128 + 128,), dtype=np.int32)
    tokens[::64] = 0
    return pack_rows(tokens, width=128)[:count]


rows_data = load_rows(a.steps * a.rows)
schedule = normalize_schedule(json.loads(a.schedule_json)) if a.schedule_json else None


def add_tensor(h, t):
    t = t.detach().cpu().contiguous()
    h.update(str(t.dtype).encode())
    h.update(str(tuple(t.shape)).encode())
    h.update(t.numpy().tobytes())


def hash_obj(obj, h):
    if isinstance(obj, torch.Tensor):
        add_tensor(h, obj)
    elif isinstance(obj, dict):
        for k in sorted(obj, key=lambda x: (str(type(x)), str(x))):
            h.update(str(k).encode())
            hash_obj(obj[k], h)
    elif isinstance(obj, (list, tuple)):
        h.update(b"[")
        for v in obj:
            hash_obj(v, h)
        h.update(b"]")
    else:
        h.update(repr(obj).encode())


def model_hash(model):
    h = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state):
        h.update(name.encode())
        add_tensor(h, state[name])
    return h.hexdigest()


def opt_hash(dense, sparse):
    h = hashlib.sha256()
    hash_obj(dense.state_dict(), h)
    h.update(b"|sparse|")
    hash_obj(sparse.state_dict(), h)
    return h.hexdigest()


torch.manual_seed(73)
model = R1(refinement=64, gqa=True, grouped=True)
dense, sparse, params = optimizers(model)
losses, norms, lrs, hashes = [], [], [], []
if a.hash == "all":
    hashes.append(model_hash(model))
t0 = time.monotonic()
for step in range(1, a.steps + 1):
    batch = np.ascontiguousarray(rows_data[(step - 1) * a.rows: step * a.rows])
    lr = learning_rate(schedule, step) if schedule is not None else a.lr
    metrics = train_step(model, dense, sparse, params, batch, a.micro, step,
                         torch.device("cpu"), lr=lr)
    losses.append(float(metrics["loss"]))
    norms.append(float(metrics["grad_norm"]))
    lrs.append(float(metrics["lr"]))
    if a.hash == "all":
        hashes.append(model_hash(model))
out = {
    "tree": a.tree, "steps": a.steps, "losses": losses, "grad_norms": norms, "lrs": lrs,
    "identity_fields": RF.identity_fields(),
    "model_hash": model_hash(model) if a.hash != "none" else None,
    "opt_hash": opt_hash(dense, sparse) if a.hash != "none" else None,
    "param_step_hashes": hashes if a.hash == "all" else None,
    "elapsed_s": time.monotonic() - t0,
}
with open(a.out, "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps({k: out[k] for k in ("tree", "losses", "lrs", "elapsed_s")}))

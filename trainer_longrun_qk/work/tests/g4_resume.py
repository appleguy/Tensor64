"""G4: Muon stop at step 30 and resume to 60 equals uninterrupted 60 steps."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("tree")
p.add_argument("run_dir")
p.add_argument("out")
a = p.parse_args()

os.environ.update({
    "T64_EXPERTS": "8", "T64_EXPERT_HIDDEN": "16", "T64_TOPK": "2",
    "T64_EXPERT_FORM": "hybrid", "T64_HYBRID_SHARED": "8", "T64_EXPERT_GAIN": "1.0",
    "T64_CONTEXT": "128", "T64_PASSES": "3", "T64_SHARED_FFN": "0",
})
os.environ["T64_OPT"] = "muon"
sys.path.insert(0, a.tree)
torch.set_num_threads(int(os.environ.get("T64_THREADS", "12")))

from trainer_core.l1.data import digest  # noqa: E402
from trainer_core.l1.model import CONTEXT, HASH_SALTS, R1  # noqa: E402
from trainer_core.l1.train import SPEC, atomic_save, optimizers, train_step  # noqa: E402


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
STEPS, BATCH_ROWS, MICRO, LR = 60, 8, 4, 3e-4
IMPL = {f.name: digest(f) for f in sorted(Path(os.path.dirname(
    sys.modules["trainer_core.l1.train"].__file__)).glob("*.py"))}


def build_identity(opt):
    identity = {
        "spec": SPEC, "manifest": "muon-g4-rows-0-480", "ctx": CONTEXT,
        "passes": 3, "reads": 21, "slots": 18, "refinement": 64, "micro": MICRO,
        "gqa": True, "grouped": True, "seed": 73, "salts": HASH_SALTS,
        "torch": str(torch.__version__), "implementation": IMPL,
    }
    if opt != "adamw":
        identity["opt"] = opt
    return identity


def batch_sha(rows, step):
    lo = step * BATCH_ROWS
    hi = lo + BATCH_ROWS
    return hashlib.sha256(np.asarray(rows[lo:hi]).tobytes()).hexdigest()


def run_steps(model, dense, sparse, params, first, last, losses):
    for step in range(first, last + 1):
        batch = np.ascontiguousarray(ROWS[(step - 1) * BATCH_ROWS: step * BATCH_ROWS])
        metrics = train_step(model, dense, sparse, params, batch, MICRO, step,
                             torch.device("cpu"), lr=LR)
        losses[step - 1] = float(metrics["loss"])


def new_model():
    torch.manual_seed(73)
    model = R1(refinement=64, gqa=True, grouped=True)
    dense, sparse, params = optimizers(model)
    return model, dense, sparse, params


identity = build_identity("muon")
identity_adam = build_identity("adamw")
switch_blocked = "opt" in identity and "opt" not in identity_adam and identity != identity_adam

# Uninterrupted 60-step run.
model, dense, sparse, params = new_model()
uninterrupted = [None] * STEPS
t0 = time.monotonic()
run_steps(model, dense, sparse, params, 1, 60, uninterrupted)
t_cont = time.monotonic() - t0
final_uninterrupted = {k: v.detach().clone() for k, v in model.state_dict().items()}

# Split run: 30 steps, checkpoint via the trainer's atomic_save, fresh objects, resume 30.
run = Path(a.run_dir)
run.mkdir(parents=True, exist_ok=True)
model, dense, sparse, params = new_model()
split = [None] * STEPS
run_steps(model, dense, sparse, params, 1, 30, split)
progress = (30 * BATCH_ROWS, 30, 30 * BATCH_ROWS * CONTEXT, 30 * BATCH_ROWS * CONTEXT)
state = {
    "model": model.state_dict(), "dense": dense.state_dict(),
    "sparse": sparse.state_dict(), "identity": identity, "progress": progress,
    "next_batch": batch_sha(ROWS, 30), "rng": torch.get_rng_state(),
    "cuda_rng": torch.get_rng_state(),
}
atomic_save(run, state)
del model, dense, sparse, params, state

with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
    loaded = torch.load(run / "latest.pt", map_location="cpu", weights_only=True)
cursor, step, live, supervised = loaded["progress"]
resume_identity_ok = loaded["identity"] == identity
resume_switch_identity_fails = loaded["identity"] != identity_adam
resume_batch_ok = loaded["next_batch"] == batch_sha(ROWS, 30)
torch.manual_seed(73)
model = R1(refinement=64, gqa=True, grouped=True)
dense, sparse, params = optimizers(model)
model.load_state_dict(loaded["model"])
dense.load_state_dict(loaded["dense"])
sparse.load_state_dict(loaded["sparse"])
torch.set_rng_state(loaded["rng"])
del loaded
run_steps(model, dense, sparse, params, 31, 60, split)
final_split = {k: v.detach().clone() for k, v in model.state_dict().items()}
params_equal = all(torch.equal(final_uninterrupted[k], final_split[k])
                   for k in final_uninterrupted)
losses_31_60_equal = split[30:60] == uninterrupted[30:60]
results = {
    "steps": STEPS, "stop_step": 30, "lr": LR,
    "uninterrupted_losses_31_60": uninterrupted[30:60],
    "resumed_losses_31_60": split[30:60],
    "losses_31_60_identical": losses_31_60_equal,
    "max_abs_loss_diff_31_60": max(abs(a - b) for a, b in
                                   zip(uninterrupted[30:60], split[30:60])),
    "final_parameters_identical": params_equal,
    "identity_has_opt_muon": identity.get("opt") == "muon",
    "adamw_identity_has_no_opt": "opt" not in identity_adam,
    "resume_with_adamw_identity_logically_rejected": resume_switch_identity_fails,
    "identity_checks_ok": bool(resume_identity_ok and resume_switch_identity_fails
                               and resume_batch_ok and switch_blocked),
    "G4_pass": bool(losses_31_60_equal and params_equal and resume_identity_ok
                    and resume_switch_identity_fails and resume_batch_ok and switch_blocked),
    "uninterrupted_seconds": t_cont,
}
with open(a.out, "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps({k: results[k] for k in (
    "losses_31_60_identical", "max_abs_loss_diff_31_60", "final_parameters_identical",
    "identity_has_opt_muon", "adamw_identity_has_no_opt", "G4_pass")}))

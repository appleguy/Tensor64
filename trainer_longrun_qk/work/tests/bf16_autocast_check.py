"""Sanity: Muon optimizer step after a bf16-autocast forward/backward with fp32 master weights."""
import json
import os
import sys

import numpy as np
import torch

tree = sys.argv[1] if len(sys.argv) > 1 else "."
os.environ.update({
    "T64_OPT": "muon", "T64_EXPERTS": "8", "T64_EXPERT_HIDDEN": "16",
    "T64_TOPK": "2", "T64_EXPERT_FORM": "hybrid", "T64_HYBRID_SHARED": "8",
    "T64_EXPERT_GAIN": "1.0", "T64_CONTEXT": "128", "T64_PASSES": "3",
    "T64_SHARED_FFN": "0",
})
sys.path.insert(0, tree)
torch.set_num_threads(int(os.environ.get("T64_THREADS", "12")))

from trainer_core.l1.model import R1  # noqa: E402
from trainer_core.l1.train import optimizers  # noqa: E402

path = "/home/tech/t64/expgrain/data-cut-bestfit/train.npy"
if os.path.exists(path):
    rows = np.array(np.load(path, mmap_mode="r")[:4])
else:
    from trainer_core.l1.data import rows as pack_rows
    rng = np.random.default_rng(73)
    tokens = rng.integers(1, 2048, size=(4 * 128 + 128,), dtype=np.int32)
    tokens[::64] = 0
    rows = pack_rows(tokens, width=128)[:4]

torch.manual_seed(73)
model = R1(refinement=64, gqa=True, grouped=False)
dense, sparse, params = optimizers(model)
model.zero_grad(set_to_none=True)
x, y, seg, pos, mask = torch.as_tensor(rows, dtype=torch.long).unbind(1)
with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
    logits, _ = model(x, seg, pos)
loss = (torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), y.flatten(),
                                          reduction="none") * mask.flatten()).sum()
loss.backward()
grad_dtypes = {str(p.grad.dtype) for p in params if p.grad is not None}
grad_sparse = model.engram.rows.weight.grad
for g in dense.param_groups:
    g["lr"] = 3e-4
before = {name: p.detach().clone() for name, p in model.named_parameters()}
dense.step()
if grad_sparse is not None:
    sparse.update(grad_sparse.coalesce(), 1.0, 3e-4)
finite = all(torch.isfinite(p).all() for p in model.parameters())
changed = sum(int(not torch.equal(before[n], p)) for n, p in model.named_parameters())
print(json.dumps({"loss": float(loss), "grad_dtypes": sorted(grad_dtypes),
                  "finite_after_step": bool(finite), "params_changed": changed,
                  "engram_sparse_grad": grad_sparse is not None}))
sys.exit(0 if finite and grad_dtypes == {"torch.float32"} else 1)

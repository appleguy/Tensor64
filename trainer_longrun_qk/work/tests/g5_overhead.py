"""G5: NS time at production 256x64 hybrid shapes and optimizer-state memory."""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import torch

p = argparse.ArgumentParser()
p.add_argument("tree")
p.add_argument("out")
a = p.parse_args()

os.environ.update({
    "T64_EXPERTS": "256", "T64_EXPERT_HIDDEN": "64", "T64_TOPK": "24",
    "T64_PASSES": "3", "T64_CONTEXT": "128", "T64_EXPERT_FORM": "hybrid",
    "T64_HYBRID_SHARED": "32", "T64_EXPERT_GAIN": "9.7897",
    "T64_SHARED_FFN": "128", "T64_PREGATE": "1",
})
os.environ.pop("T64_OPT", None)
sys.path.insert(0, a.tree)
torch.set_num_threads(int(os.environ.get("T64_THREADS", "12")))

from trainer_core.l1.model import R1  # noqa: E402
from trainer_core.l1.train import newton_schulz5, optimizers  # noqa: E402

# Build on meta to enumerate the production model without allocating its weights.
with torch.device("meta"):
    meta_model = R1(refinement=128, gqa=True, grouped=True)
sparse = meta_model.engram.rows.weight
excluded = {"embedding.weight", "engram.filter", "attention_gain",
            "ffn_gain", "reread_gain"}
muon_shapes = defaultdict(int)
adam_shapes = defaultdict(int)
muon_params = adam_params = sparse_params = 0
total_params = 0
for name, param in meta_model.named_parameters():
    n = param.numel()
    total_params += n
    if param is sparse:
        sparse_params += n
    elif param.ndim >= 2 and name not in excluded:
        if name.endswith(".router.weight"):
            adam_shapes[tuple(param.shape)] += 1
            adam_params += n
        else:
            muon_shapes[tuple(param.shape)] += 1
            muon_params += n
    else:
        adam_shapes[tuple(param.shape)] += 1
        adam_params += n

# Measure NS on flux CPU for every unique Muon shape, scaled by occurrence count.
torch.manual_seed(73)
shape_times = []
total_ns_seconds = 0.0
total_flops = 0
for shape, count in sorted(muon_shapes.items()):
    # warmup once on a smaller/same tensor
    x = torch.randn(*shape)
    newton_schulz5(x, steps=5)
    best = None
    for _ in range(3):
        x = torch.randn(*shape)
        t0 = time.monotonic()
        y = newton_schulz5(x, steps=5)
        dt = time.monotonic() - t0
        best = dt if best is None else min(best, dt)
    rows, cols = shape[-2], shape[-1]
    r, c = min(rows, cols), max(rows, cols)
    batch = 1
    for d in shape[:-2]:
        batch *= d
    flops_per_tensor = 30 * batch * r * r * c  # 5 iters * 3 bmm * 2*B*r*r*c
    shape_times.append({"shape": list(shape), "count": count,
                        "seconds_per_tensor": best,
                        "seconds_total": best * count,
                        "gflops_per_tensor": flops_per_tensor / 1e9})
    total_ns_seconds += best * count
    total_flops += flops_per_tensor * count

bytes_per_elem = 4
dense_params = muon_params + adam_params
adamw_state = 2 * dense_params * bytes_per_elem
muon_state = 1 * muon_params * bytes_per_elem + 2 * adam_params * bytes_per_elem
delta_state = muon_state - adamw_state
rowadam_state = 2 * sparse_params * bytes_per_elem
result = {
    "config": {"experts": 256, "expert_hidden": 64, "topk": 24, "passes": 3,
               "context": 128, "expert_form": "hybrid", "hybrid_shared": 32,
               "expert_gain": 9.7897, "shared_ffn": 128, "pregate": 1},
    "parameters": {
        "total": total_params, "dense": dense_params, "muon": muon_params,
        "adamw_dense": adam_params, "sparse_engram_rows": sparse_params,
    },
    "shapes_muon": [{"shape": list(k), "count": v, "numel": v * int(torch.tensor(k).prod())}
                    for k, v in sorted(muon_shapes.items())],
    "shapes_adamw_dense": [{"shape": list(k), "count": v,
                            "numel": v * int(torch.tensor(k).prod())}
                           for k, v in sorted(adam_shapes.items())],
    "state_bytes": {
        "adamw_dense": adamw_state, "muon_dense": muon_state,
        "delta_muon_minus_adamw": delta_state,
        "adamw_dense_gb": adamw_state / 1e9, "muon_dense_gb": muon_state / 1e9,
        "delta_gb": delta_state / 1e9,
        "rowadam_sparse_gb_unchanged": rowadam_state / 1e9,
        "total_with_sparse_adamw_gb": (adamw_state + rowadam_state) / 1e9,
        "total_with_sparse_muon_gb": (muon_state + rowadam_state) / 1e9,
    },
    "ns_cpu": {
        "threads": torch.get_num_threads(),
        "total_seconds_per_update": total_ns_seconds,
        "total_gflops_per_update": total_flops / 1e9,
        "effective_gflops_per_second": (total_flops / 1e9) / total_ns_seconds,
        "per_shape": shape_times,
    },
}
with open(a.out, "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps({"params": result["parameters"],
                  "state_gb": {k: result["state_bytes"][k] for k in (
                      "adamw_dense_gb", "muon_dense_gb", "delta_gb",
                      "rowadam_sparse_gb_unchanged")},
                  "ns_seconds_per_update": total_ns_seconds,
                  "ns_gflops_per_update": total_flops / 1e9,
                  "effective_gflops_per_s": (total_flops / 1e9) / total_ns_seconds},
                 indent=2))

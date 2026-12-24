"""G2: Newton-Schulz orthogonalization quality and batched equivalence (CPU)."""
import json
import os
import sys

import torch

tree = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, tree)
torch.set_num_threads(int(os.environ.get("T64_THREADS", "12")))

from trainer_core.l1.train import newton_schulz5  # noqa: E402


def report(label, out, in_matrix):
    sv = torch.linalg.svdvals(out.float())
    lo, hi = float(sv.min()), float(sv.max())
    ok = bool(lo >= 0.6 and hi <= 1.2)
    print(json.dumps({"test": label, "shape": list(in_matrix.shape), "sv_min": lo,
                      "sv_max": hi, "within_0.6_1.2": ok}), flush=True)
    return ok


torch.manual_seed(73)  # trainer default seed, fresh draw for each test matrix
rect = torch.randn(64, 256)
y_rect = newton_schulz5(rect, steps=5)
ok_rect = report("64x256", y_rect, rect)

torch.manual_seed(73)
batch = torch.randn(8, 64, 64)
y_batch = newton_schulz5(batch, steps=5)
ok_batch = report("8x64x64", y_batch, batch)

loop = torch.stack([newton_schulz5(batch[i], steps=5) for i in range(batch.shape[0])])
diff = float((y_batch - loop).abs().max())
print(json.dumps({"test": "batched_vs_loop_8x64x64", "max_abs_diff": diff,
                  "within_1e-5": diff <= 1e-5}), flush=True)

# Also check rectangular batched expert-like shapes both orientations.
rect_diffs = []
for shape in [(8, 64, 256), (8, 512, 64), (8, 16, 512)]:
    torch.manual_seed(73)
    x = torch.randn(*shape)
    y = newton_schulz5(x, steps=5)
    lp = torch.stack([newton_schulz5(x[i], steps=5) for i in range(shape[0])])
    d = float((y - lp).abs().max())
    sv = torch.linalg.svdvals(y.float())
    print(json.dumps({"test": "batched_shape", "shape": list(shape),
                      "max_abs_diff": d, "within_1e-5": d <= 1e-5,
                      "sv_min": float(sv.min()), "sv_max": float(sv.max())}), flush=True)
    rect_diffs.append(d)

g2_pass = bool(ok_rect and ok_batch and diff <= 1e-5
               and all(d <= 1e-5 for d in rect_diffs))
print(json.dumps({"g2_pass": g2_pass}))
if len(sys.argv) > 2:
    with open(sys.argv[2], "w") as f:
        json.dump({"seed": 73, "pass": g2_pass, "ok_64x256": ok_rect,
                   "ok_8x64x64": ok_batch, "max_abs_diff_8x64x64": diff,
                   "max_abs_diff_other_batched": max(rect_diffs)}, f, indent=2)
sys.exit(0 if g2_pass else 1)

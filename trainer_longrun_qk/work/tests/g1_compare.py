"""G1: default (T64_OPT unset) bit-identity of work-n1m against work-n1z."""
import argparse
import json
import os
import subprocess
import sys

import torch

p = argparse.ArgumentParser()
p.add_argument("--tree-a", required=True)
p.add_argument("--tree-b", required=True)
p.add_argument("--out", required=True)
p.add_argument("--steps", type=int, default=6)
a = p.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
worker = os.path.join(here, "g1_worker.py")
record = {"tree_a": a.tree_a, "tree_b": a.tree_b, "steps": a.steps}
for tag, tree in (("a", a.tree_a), ("b", a.tree_b)):
    env = dict(os.environ)
    env.pop("T64_OPT", None)
    out_prefix = a.out + "-" + tag
    r = subprocess.run([sys.executable, worker, tree, out_prefix], env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        sys.exit(r.returncode)
    record[tag] = json.load(open(out_prefix + ".json"))
    record[tag + "_state"] = torch.load(out_prefix + ".pt", map_location="cpu",
                                       weights_only=True)

losses_equal = record["a"]["losses"] == record["b"]["losses"]
norms_equal = record["a"]["grad_norms"] == record["b"]["grad_norms"]
hashes_equal = record["a"]["param_hashes"] == record["b"]["param_hashes"]
params_equal = True
param_diffs = []
ta, tb = record["a_state"]["model"], record["b_state"]["model"]
if set(ta) != set(tb):
    params_equal = False
    param_diffs.append("state dict key mismatch")
for name in sorted(set(ta) & set(tb)):
    if not torch.equal(ta[name], tb[name]):
        params_equal = False
        param_diffs.append({"name": name, "max_abs_diff": float((ta[name] - tb[name]).abs().max())})
dense_equal = True
for k in record["a_state"]["dense"]["state"]:
    sa = record["a_state"]["dense"]["state"][k]
    sb = record["b_state"]["dense"]["state"][k]
    for kk in sa:
        if not torch.equal(sa[kk], sb[kk]):
            dense_equal = False
sparse_equal = all(torch.equal(record["a_state"]["sparse"][k], record["b_state"]["sparse"][k])
                   for k in record["a_state"]["sparse"])
record_summary = {
    "steps": a.steps,
    "losses_a": record["a"]["losses"], "losses_b": record["b"]["losses"],
    "losses_equal": losses_equal,
    "grad_norms_equal": norms_equal,
    "param_hashes_equal": hashes_equal,
    "all_parameters_equal": params_equal,
    "param_diffs": param_diffs,
    "dense_optimizer_state_equal": dense_equal,
    "sparse_optimizer_state_equal": sparse_equal,
    "G1_pass": bool(losses_equal and norms_equal and hashes_equal and params_equal
                    and dense_equal and sparse_equal),
}
with open(a.out + "-summary.json", "w") as f:
    json.dump(record_summary, f, indent=2)
print(json.dumps(record_summary, indent=2))
sys.exit(0 if record_summary["G1_pass"] else 1)

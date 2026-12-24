"""G1 CLI check: 6-step tiny CPU train.py run on work-n1z and work-n1m bit-identical."""
import argparse
import json
import os
import subprocess
import sys

import torch

p = argparse.ArgumentParser()
p.add_argument("--tree-a", required=True)
p.add_argument("--tree-b", required=True)
p.add_argument("--data", required=True)
p.add_argument("--work", required=True)
p.add_argument("--steps", type=int, default=6)
a = p.parse_args()

env = dict(os.environ)
env.pop("T64_OPT", None)
env.update({
    "T64_EXPERTS": "8", "T64_EXPERT_HIDDEN": "16", "T64_TOPK": "2",
    "T64_EXPERT_FORM": "hybrid", "T64_HYBRID_SHARED": "8", "T64_EXPERT_GAIN": "1.0",
    "T64_CONTEXT": "128", "T64_PASSES": "3", "T64_SHARED_FFN": "0",
    "CUDA_VISIBLE_DEVICES": "",
})
os.makedirs(a.work, exist_ok=True)
runs = {}
for tag, tree in (("a", a.tree_a), ("b", a.tree_b)):
    run = os.path.join(a.work, "run_" + tag)
    cmd = ["taskset", "-c", "12-23", "/home/tech/t64/trainer-infra-20261216/venv-infra/bin/python",
           "-m", "trainer_core.l1.train", "--data", a.data, "--run", run,
           "--micro", "8", "--steps", str(a.steps), "--checkpoint-every", str(a.steps),
           "--seed", "73", "--refinement", "64"]
    env2 = dict(env)
    env2["PYTHONPATH"] = tree
    print("running", tag, " ".join(cmd), flush=True)
    out = subprocess.run(cmd, env=env2, capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stdout[-4000:])
        print(out.stderr[-4000:], file=sys.stderr)
        sys.exit(out.returncode)
    updates = []
    checkpoints = []
    for line in out.stdout.splitlines():
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("event") == "update":
            updates.append({"step": obj["step"], "loss": obj["loss"],
                            "grad_norm": obj["grad_norm"], "lr": obj["lr"],
                            "valid_targets": obj["valid_targets"]})
        elif obj.get("event") == "checkpoint":
            checkpoints.append(obj)
    ckpt = torch.load(os.path.join(run, "latest.pt"), map_location="cpu",
                      weights_only=True)
    runs[tag] = {"updates": updates, "checkpoints": checkpoints, "ckpt": ckpt}

ta = runs["a"]["ckpt"]
tb = runs["b"]["ckpt"]
model_equal = (set(ta["model"]) == set(tb["model"]) and
               all(torch.equal(ta["model"][k], tb["model"][k]) for k in ta["model"]))
dense_equal = True
for k in ta["dense"]["state"]:
    for kk in ta["dense"]["state"][k]:
        if not torch.equal(ta["dense"]["state"][k][kk], tb["dense"]["state"][k][kk]):
            dense_equal = False
sparse_equal = all(torch.equal(ta["sparse"][k], tb["sparse"][k]) for k in ta["sparse"])
updates_equal = runs["a"]["updates"] == runs["b"]["updates"]
summary = {
    "steps": a.steps,
    "updates_a": runs["a"]["updates"], "updates_b": runs["b"]["updates"],
    "updates_equal": updates_equal,
    "all_parameters_equal": model_equal,
    "dense_optimizer_state_equal": dense_equal,
    "sparse_optimizer_state_equal": sparse_equal,
    "identity_keys_a": sorted(ta["identity"]),
    "identity_keys_b": sorted(tb["identity"]),
    "opt_in_identity_a": "opt" in ta["identity"],
    "opt_in_identity_b": "opt" in tb["identity"],
    "G1_cli_pass": bool(updates_equal and model_equal and dense_equal and sparse_equal),
}
with open(os.path.join(a.work, "g1_cli_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
sys.exit(0 if summary["G1_cli_pass"] else 1)

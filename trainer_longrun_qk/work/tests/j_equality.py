"""Check (1): 4-update CPU loss/parameter/optimizer equality of work-n1r (flags OFF) vs work-n1m."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--tree-a", required=True)
p.add_argument("--tree-b", required=True)
p.add_argument("--workdir", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()

work = Path(a.workdir)
work.mkdir(parents=True, exist_ok=True)
worker = str(Path(__file__).with_name("j_worker.py"))
FLAGS = ("T64_DS", "T64_WSD", "T64_GAIN_INIT", "T64_PASS_EMBED", "T64_ROUTER_LR",
         "T64_ROUTER_TEMP", "T64_ENGRAM_LR", "T64_ENGRAM_CLIP", "T64_ENGRAM_NOWD")


def run(tag, tree, opt):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    for key in FLAGS:
        env.pop(key, None)
    env.pop("T64_OPT", None)
    if opt is not None:
        env["T64_OPT"] = opt
    out = str(work / f"eq-{tag}.json")
    r = subprocess.run([sys.executable, worker, tree, out, "--steps", "4", "--rows", "8",
                        "--micro", "4", "--hash", "all"], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        sys.exit(r.returncode)
    with open(out) as f:
        return json.load(f)

summary = {"steps": 4, "rows_per_step": 8, "micro": 4, "tree_a": a.tree_a, "tree_b": a.tree_b,
           "cases": {}}
all_pass = True
for opt, label in ((None, "adamw_default"), ("muon", "muon")):
    ra = run(label + "-a", a.tree_a, opt)
    rb = run(label + "-b", a.tree_b, opt)
    checks = {
        "losses_equal": ra["losses"] == rb["losses"],
        "grad_norms_equal": ra["grad_norms"] == rb["grad_norms"],
        "lrs_equal": ra["lrs"] == rb["lrs"],
        "param_step_hashes_equal": ra["param_step_hashes"] == rb["param_step_hashes"],
        "final_model_hash_equal": ra["model_hash"] == rb["model_hash"],
        "optimizer_state_hash_equal": ra["opt_hash"] == rb["opt_hash"],
        "identity_fields_empty": ra["identity_fields"] == {} and rb["identity_fields"] == {},
    }
    ok = all(checks.values())
    all_pass = all_pass and ok
    summary["cases"][label] = {
        "opt": opt, "checks": checks, "pass": ok,
        "losses_a": ra["losses"], "losses_b": rb["losses"],
        "lrs": ra["lrs"], "model_hash_a": ra["model_hash"], "model_hash_b": rb["model_hash"],
        "opt_hash_a": ra["opt_hash"], "opt_hash_b": rb["opt_hash"],
    }
summary["pass"] = all_pass
with open(a.out, "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
sys.exit(0 if all_pass else 1)

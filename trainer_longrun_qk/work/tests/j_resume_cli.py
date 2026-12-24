"""Check (3): train.py CLI stop/resume bit-identical with flags ON and identity rejection when OFF."""
import argparse
import json
import os
import subprocess
import sys

import torch

p = argparse.ArgumentParser()
p.add_argument("--tree", required=True)
p.add_argument("--data", required=True)
p.add_argument("--work", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()

py = sys.executable
ON = {
    "T64_DS": "0.3", "T64_GAIN_INIT": "1", "T64_PASS_EMBED": "1",
    "T64_ROUTER_LR": "2", "T64_ROUTER_TEMP": "2", "T64_ENGRAM_LR": "5",
    "T64_ENGRAM_CLIP": "1", "T64_ENGRAM_NOWD": "1",
}
base = dict(os.environ)
for key in list(ON) + ["T64_WSD"]:
    base.pop(key, None)
base.update({
    "T64_EXPERTS": "8", "T64_EXPERT_HIDDEN": "16", "T64_TOPK": "2",
    "T64_EXPERT_FORM": "hybrid", "T64_HYBRID_SHARED": "8", "T64_EXPERT_GAIN": "1.0",
    "T64_CONTEXT": "128", "T64_PASSES": "3", "T64_SHARED_FFN": "0",
    "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": a.tree, "T64_OPT": "muon",
})
os.makedirs(a.work, exist_ok=True)


def call(run, steps, resume, flags):
    env = dict(base)
    for key in ON:
        env.pop(key, None)
    env.update(flags)
    cmd = [py, "-B", "-m", "trainer_core.l1.train", "--data", a.data, "--run", run,
           "--micro", "8", "--steps", str(steps), "--checkpoint-every", str(steps),
           "--seed", "73", "--refinement", "64"]
    if resume:
        cmd.append("--resume")
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=a.tree)
    losses = []
    for line in r.stdout.splitlines():
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("event") == "update":
            losses.append(obj["loss"])
    return r.returncode, losses, r.stdout, r.stderr


cont_run = os.path.join(a.work, "cont")
split_run = os.path.join(a.work, "split")
summary = {}
rc1, losses_cont, out1, err1 = call(cont_run, 4, False, ON)
summary["continuous_rc"] = rc1
if rc1 != 0:
    summary["stderr"] = err1[-3000:]
    json.dump(summary, open(a.out, "w"), indent=2)
    print(json.dumps(summary, indent=2))
    sys.exit(rc1)
rc2, losses_a, out2, err2 = call(split_run, 2, False, ON)
rc3, losses_b, out3, err3 = call(split_run, 4, True, ON)
rc4, _, _, err4 = call(split_run, 4, True, {})
m1 = torch.load(os.path.join(cont_run, "latest.pt"), map_location="cpu", weights_only=True)
m2 = torch.load(os.path.join(split_run, "latest.pt"), map_location="cpu", weights_only=True)
params_equal = all(torch.equal(m1["model"][k], m2["model"][k]) for k in m1["model"])
sparse_equal = all(torch.equal(m1["sparse"][k], m2["sparse"][k]) for k in m1["sparse"])
losses_split_all = losses_a + losses_b
summary.update({
    "flags_on": ON,
    "losses_cont": losses_cont,
    "losses_split_all": losses_split_all,
    "losses_3_4_identical": losses_cont[2:4] == losses_split_all[2:4],
    "final_parameters_identical": params_equal,
    "sparse_state_identical": sparse_equal,
    "identity_fields": {k: m2["identity"].get(k) for k in
                        ("ds", "gain_init", "pass_embed", "router_lr", "router_temp",
                         "engram_lr", "engram_clip", "engram_nowd")},
    "resume_with_flags_off_rc": rc4,
    "resume_with_flags_off_error": (err4.strip().splitlines()[-1] if err4.strip() else ""),
    "switch_blocked": bool(rc4 != 0 and "checkpoint identity" in err4),
})
summary["pass"] = bool(rc1 == 0 and rc2 == 0 and rc3 == 0
                       and summary["losses_3_4_identical"] and params_equal and sparse_equal
                       and rc4 != 0 and "checkpoint identity" in err4
                       and summary["identity_fields"].get("ds") == 0.3
                       and summary["identity_fields"].get("router_lr") == 2.0)
with open(a.out, "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
sys.exit(0 if summary["pass"] else 1)

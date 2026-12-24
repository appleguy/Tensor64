"""Extra end-to-end train.py CLI Muon stop/resume check (2+2 vs 4 steps) and opt switch guard."""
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
a = p.parse_args()

py = "/home/tech/t64/trainer-infra-20261216/venv-infra/bin/python"
env = dict(os.environ)
env.pop("T64_OPT", None)
env.update({
    "T64_EXPERTS": "8", "T64_EXPERT_HIDDEN": "16", "T64_TOPK": "2",
    "T64_EXPERT_FORM": "hybrid", "T64_HYBRID_SHARED": "8", "T64_EXPERT_GAIN": "1.0",
    "T64_CONTEXT": "128", "T64_PASSES": "3", "T64_SHARED_FFN": "0",
    "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": a.tree,
})
os.makedirs(a.work, exist_ok=True)


def call(run, steps, resume, opt):
    e = dict(env)
    if opt is None:
        e.pop("T64_OPT", None)
    else:
        e["T64_OPT"] = opt
    cmd = ["taskset", "-c", "12-23", py, "-m", "trainer_core.l1.train",
           "--data", a.data, "--run", run, "--micro", "8", "--steps", str(steps),
           "--checkpoint-every", str(steps), "--seed", "73", "--refinement", "64"]
    if resume:
        cmd.append("--resume")
    r = subprocess.run(cmd, env=e, capture_output=True, text=True)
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
rc1, losses_cont, out1, err1 = call(cont_run, 4, False, "muon")
if rc1 != 0:
    print(out1[-3000:], err1[-3000:])
    sys.exit(rc1)
rc2, losses_a, out2, err2 = call(split_run, 2, False, "muon")
if rc2 != 0:
    print(out2[-3000:], err2[-3000:])
    sys.exit(rc2)
rc3, losses_b, out3, err3 = call(split_run, 4, True, "muon")
if rc3 != 0:
    print(out3[-3000:], err3[-3000:])
    sys.exit(rc3)
rc4, _, out4, err4 = call(split_run, 4, True, None)
m1 = torch.load(os.path.join(cont_run, "latest.pt"), map_location="cpu", weights_only=True)
m2 = torch.load(os.path.join(split_run, "latest.pt"), map_location="cpu", weights_only=True)
params_equal = all(torch.equal(m1["model"][k], m2["model"][k]) for k in m1["model"])
losses_split_all = losses_a + losses_b
summary = {
    "losses_cont": losses_cont,
    "losses_split_all": losses_split_all,
    "losses_3_4_identical": losses_cont[2:4] == losses_split_all[2:4],
    "final_parameters_identical": params_equal,
    "opt_in_identity": "opt" in m2["identity"] and m2["identity"]["opt"] == "muon",
    "resume_with_T64_OPT_unset_rc": rc4,
    "resume_with_T64_OPT_unset_error": (err4.strip().splitlines()[-1] if err4.strip() else ""),
    "switch_blocked": bool(rc4 != 0 and "checkpoint identity" in err4),
    "G4_cli_pass": bool(losses_cont[2:4] == losses_split_all[2:4] and params_equal
                        and rc4 != 0 and "checkpoint identity" in err4),
}
with open(os.path.join(a.work, "g4_cli_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
sys.exit(0 if summary["G4_cli_pass"] else 1)

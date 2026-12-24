"""Check (2): each flag ON runs 3 CPU updates on a tiny config and changes losses."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--tree", required=True)
p.add_argument("--workdir", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()

work = Path(a.workdir)
work.mkdir(parents=True, exist_ok=True)
worker = str(Path(__file__).with_name("j_worker.py"))
FLAGS = ("T64_DS", "T64_WSD", "T64_GAIN_INIT", "T64_PASS_EMBED", "T64_ROUTER_LR",
         "T64_ROUTER_TEMP", "T64_ENGRAM_LR", "T64_ENGRAM_CLIP", "T64_ENGRAM_NOWD")
LR = "0.003"
WSD_OFF = json.dumps({"kind": "cosine", "lr": 0.0016, "lr_final": 0.0,
                      "start_step": 1, "updates": 4})
WSD_ON = json.dumps({"kind": "wsd", "lr": 0.0016, "lr_final": 0.0,
                     "start_step": 1, "updates": 4})
CASES = [
    ("T64_DS", "0.3"), ("T64_GAIN_INIT", "1"), ("T64_PASS_EMBED", "1"),
    ("T64_ROUTER_LR", "2"), ("T64_ROUTER_TEMP", "2"), ("T64_ENGRAM_LR", "5"),
    ("T64_ENGRAM_CLIP", "1"), ("T64_ENGRAM_NOWD", "1"),
]


def run(tag, env_extra, opt, schedule=None):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    for key in FLAGS:
        env.pop(key, None)
    env.pop("T64_OPT", None)
    if opt is not None:
        env["T64_OPT"] = opt
    env.update(env_extra)
    out = str(work / f"flag-{tag}.json")
    cmd = [sys.executable, worker, a.tree, out, "--steps", "3", "--rows", "8",
           "--micro", "4", "--hash", "none"]
    if schedule is not None:
        cmd += ["--schedule-json", schedule]
    else:
        cmd += ["--lr", LR]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        return {"returncode": r.returncode, "stdout": r.stdout[-2000:], "stderr": r.stderr[-3000:]}
    with open(out) as f:
        return json.load(f)


summary = {"steps": 3, "rows_per_step": 8, "micro": 4, "cases": {}}
all_pass = True
for opt, label in ((None, "adamw"), ("muon", "muon")):
    off = run(label + "-off", {}, opt, schedule=None)
    if "returncode" in off:
        print(off)
        sys.exit(1)
    for var, value in CASES:
        on = run(label + "-" + var, {var: value}, opt, schedule=None)
        ok = ("returncode" not in on and len(on["losses"]) == 3
              and all(map(lambda x: x == x and abs(x) < 1e300, on["losses"]))
              and on["losses"] != off["losses"]
              and on["identity_fields"] != {})
        all_pass = all_pass and ok
        summary["cases"][f"{label}:{var}={value}"] = {
            "pass": ok, "losses_off": off["losses"], "losses_on": on.get("losses"),
            "max_abs_loss_diff": (max(abs(x - y) for x, y in zip(on["losses"], off["losses"]))
                                  if "losses" in on else None),
            "identity_fields": on.get("identity_fields"),
            **({"error": on} if "returncode" in on else {}),
        }

off = run("muon-wsd-off", {}, "muon", schedule=WSD_OFF)
on = run("muon-wsd-on", {"T64_WSD": "1"}, "muon", schedule=WSD_ON)
ok = ("returncode" not in off and "returncode" not in on
      and on["losses"] != off["losses"] and on["identity_fields"] == {"wsd": True})
all_pass = all_pass and ok
summary["cases"]["muon:T64_WSD=1 (kind wsd vs cosine)"] = {
    "pass": ok, "losses_off_cosine": off.get("losses"), "losses_on_wsd": on.get("losses"),
    "max_abs_loss_diff": (max(abs(x - y) for x, y in zip(on["losses"], off["losses"]))
                          if "losses" in on and "losses" in off else None),
    "lrs_off_cosine": off.get("lrs"), "lrs_on_wsd": on.get("lrs"),
    "identity_fields": on.get("identity_fields"),
    **({"error": on} if "returncode" in on else {}),
}
summary["pass"] = all_pass
with open(a.out, "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
sys.exit(0 if all_pass else 1)

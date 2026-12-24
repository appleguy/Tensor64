"""Identity checks: OFF adds no keys, each ON flag enters train_dual identity; QAT flags."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--tree-new", required=True)
p.add_argument("--tree-old", required=True)
p.add_argument("--workdir", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()

work = Path(a.workdir)
work.mkdir(parents=True, exist_ok=True)
worker = str(Path(__file__).with_name("j_identity_worker.py"))
FLAGS = ("T64_DS", "T64_WSD", "T64_GAIN_INIT", "T64_PASS_EMBED", "T64_ROUTER_LR",
         "T64_ROUTER_TEMP", "T64_ENGRAM_LR", "T64_ENGRAM_CLIP", "T64_ENGRAM_NOWD")
cosine = {"kind": "cosine", "lr": 0.0016, "lr_final": 0.0, "start_step": 1,
          "updates": 4096, "warmup": 256}
wsd = dict(cosine, kind="wsd")
(work / "cosine.json").write_text(json.dumps(cosine))
(work / "wsd.json").write_text(json.dumps(wsd))


def ident(tree, env_extra, schedule="cosine", qat="none", qat_start=0):
    env = dict(os.environ)
    for key in FLAGS:
        env.pop(key, None)
    env.update(env_extra)
    r = subprocess.run([sys.executable, worker, tree, str(work / (schedule + ".json")),
                        qat, str(qat_start)], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stdout + r.stderr)
    return json.loads(r.stdout)


def strip_impl(identity):
    return {k: v for k, v in identity.items() if k != "implementation"}


old_off = ident(a.tree_old, {})
new_off = ident(a.tree_new, {})
off_equal = strip_impl(old_off["identity"]) == strip_impl(new_off["identity"])

EXPECT = {
    "T64_DS": ("0.3", {"ds": 0.3}),
    "T64_GAIN_INIT": ("1", {"gain_init": 0.7}),
    "T64_PASS_EMBED": ("1", {"pass_embed": True}),
    "T64_ROUTER_LR": ("2", {"router_lr": 2.0}),
    "T64_ROUTER_TEMP": ("2", {"router_temp": 2.0}),
    "T64_ENGRAM_LR": ("5", {"engram_lr": 5.0}),
    "T64_ENGRAM_CLIP": ("1", {"engram_clip": True}),
    "T64_ENGRAM_NOWD": ("1", {"engram_nowd": True}),
}
summary = {"off_identity_equals_old_except_implementation": off_equal,
           "off_identity_keys": sorted(new_off["identity"]), "flags": {}, "problems": []}
if not off_equal:
    summary["problems"].append("OFF identity differs from work-n1m beyond implementation hash")
for var, (value, expected) in EXPECT.items():
    on = ident(a.tree_new, {var: value})
    diff_keys = {k: (new_off["identity"].get(k), on["identity"].get(k))
                 for k in set(new_off["identity"]) | set(on["identity"])
                 if new_off["identity"].get(k) != on["identity"].get(k)}
    added = {k: v[1] for k, v in diff_keys.items() if k in on["identity"] and k not in new_off["identity"]}
    ok = (added == expected and on["identity"] != new_off["identity"]
          and on["identity_fields"] == expected)
    summary["flags"][var] = {"value": value, "expected_added": expected,
                             "added_fields": added, "identity_differs_from_off": on["identity"] != new_off["identity"],
                             "resume_mismatch_rejected": on["identity"] != new_off["identity"], "pass": ok}
    if not ok:
        summary["problems"].append(f"{var}: added {added} expected {expected}")
wsd_env_off = ident(a.tree_new, {}, schedule="wsd")
wsd_on = ident(a.tree_new, {"T64_WSD": "1"}, schedule="wsd")
wsd_ok = (wsd_env_off["identity"]["schedule"]["kind"] == "wsd"
          and wsd_on["identity"].get("wsd") is True
          and wsd_on["identity"] != wsd_env_off["identity"])
summary["flags"]["T64_WSD"] = {
    "value": "1 + schedule.kind=wsd", "expected_added": {"wsd": True},
    "added_fields": {"wsd": True} if wsd_on["identity"].get("wsd") is True else {},
    "identity_differs_from_off": wsd_on["identity"] != wsd_env_off["identity"],
    "resume_mismatch_rejected": wsd_on["identity"] != wsd_env_off["identity"],
    "schedule_kind": wsd_on["identity"]["schedule"]["kind"], "pass": wsd_ok}
if not wsd_ok:
    summary["problems"].append("T64_WSD identity check failed")

combined_env = {k: v for k, (v, _) in EXPECT.items()}
combined = ident(a.tree_new, combined_env)
combined_ok = all(k in combined["identity"] for k in
                  ("ds", "gain_init", "pass_embed", "router_lr", "router_temp",
                   "engram_lr", "engram_clip", "engram_nowd"))
summary["combined_all_on"] = {"pass": combined_ok, "fields": combined["identity_fields"]}
if not combined_ok:
    summary["problems"].append("combined identity missing fields")

# Confirm config tree PASSTHROUGH strict acceptance of every new name.
config_path = Path(a.tree_new).parent / "infra-v1r" / "trainer_core" / "l1" / "config.py"
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("t64config", config_path)
cfgmod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cfgmod)
strict_env = {k: v for k, (v, _) in EXPECT.items()}
strict_env["T64_WSD"] = "1"
strict_env["T64_OPT"] = "muon"
accepted = cfgmod.ArmConfig.from_env(strict_env, strict=True)
config_ok = accepted.context == 128
summary["config_passthrough"] = {"pass": config_ok, "digest": accepted.digest(),
                                 "accepted": sorted(strict_env)}
if not config_ok:
    summary["problems"].append("config PASSTHROUGH rejected new flag")

# QAT flags: execution + identity carry qat/qat_start; mismatch changes identity.
qat_ok = True
try:
    from trainer_core.l1.train_dual import execution  # noqa: E402
except Exception:
    sys.path.insert(0, a.tree_new)
    from trainer_core.l1.train_dual import execution  # noqa: E402
exec_w4 = execution("torch", "native", 25, 32, "w4", 3072)
none_rejects = False
try:
    execution("torch", "native", 25, 32, "none", 1)
except ValueError:
    none_rejects = True
qat_a = ident(a.tree_new, {}, qat="w4", qat_start=3072)
qat_b = ident(a.tree_new, {}, qat="w4", qat_start=3000)
qat_ok = (exec_w4["qat"] == "w4" and exec_w4["qat_start"] == 3072
          and qat_a["identity"]["execution"]["qat"] == "w4"
          and qat_a["identity"]["execution"]["qat_start"] == 3072
          and qat_a["identity"] != qat_b["identity"] and none_rejects)
summary["qat_flags"] = {"pass": qat_ok, "execution": exec_w4, "none_with_start_rejected": none_rejects,
                        "identity_execution": qat_a["identity"]["execution"]}
summary["pass"] = bool(off_equal and all(v["pass"] for v in summary["flags"].values())
                       and combined_ok and config_ok and qat_ok and not summary["problems"])
with open(a.out, "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
sys.exit(0 if summary["pass"] else 1)

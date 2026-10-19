"""W5 X2 (Engram rows 12x, ~817M params) GPU memory smoke: the exact queue train argv for W5P_X2_engram12x_sd_50m, cut to
30 steps, run directly on one GPU while nvidia-smi records peak memory. Usage on WRX80: python w5_x2_memory_smoke.py <gpu>.
Output: T:\\z-scratch\\t64q1\\direct\\w5_x2_smoke\\ (train.log, peak.json); run dir deleted afterwards."""
from __future__ import annotations
import json, os, shutil, subprocess, sys, threading, time
from pathlib import Path

REPO = Path(r"T:\z-scratch\t64q1\repo")
HERE = Path(r"T:\z-scratch\t64q1\direct\w5_x2_smoke")
LADDER = HERE / "w5_codesign_proxy_ladder_v1.json"
sys.path.insert(0, str(REPO))
import experiments.t64_quality.queue_english_facts_long_wrx80_v2 as q  # noqa: E402

gpu = sys.argv[1] if len(sys.argv) > 1 else "1"
ent = next(dict(j) for j in json.loads(LADDER.read_text(encoding="utf-8")) if j["id"] == "W5P_X2_engram12x_sd_50m")
jid = ent["id"] = "SMOKE_W5P_X2"
ent["train"] = dict(ent["train"], steps=30, ckpt_every=30, val_every=30)
ent["keep_ckpts"] = 1
q.validate_append_entry(ent, set())
q.register_appended({"appended": {jid: ent}})
argv = q.command({"run": jid, "kind": "train"})
save = HERE / "run"
argv[argv.index("--save-dir") + 1] = str(save)
argv[argv.index("--log-every") + 1] = "5"
shutil.rmtree(save, ignore_errors=True)
peak, stop = {"mib": 0}, threading.Event()


def poll():
    while not stop.is_set():
        out = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip().split(",")
        if len(out) == 2:
            peak["mib"] = max(peak["mib"], int(out[0])); peak["total"] = int(out[1])
        time.sleep(0.5)


env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu, PYTHONPATH=str(REPO))
threading.Thread(target=poll, daemon=True).start()
t0 = time.time()
with (HERE / "train.log").open("w", encoding="utf-8") as log:
    rc = subprocess.run(argv, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
stop.set()
res = {"rc": rc, "gpu": gpu, "peak_mib": peak["mib"], "total_mib": peak.get("total"), "wall_s": round(time.time() - t0, 1),
       "argv": argv}
(HERE / "peak.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
shutil.rmtree(save, ignore_errors=True)
print(json.dumps({k: v for k, v in res.items() if k != "argv"}))

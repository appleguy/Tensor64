#!/usr/bin/env python3
"""Push the current trainer code to a live pod (data stays). Then restart the trainer.

  python3 tools/push_code.py                 # code only, reads state/live.json
  python3 tools/push_code.py --restart       # code + kill/restart the trainer on the pod
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path

ROOT = Path(os.environ.get("T64_RUNPOD_ROOT") or Path(__file__).resolve().parents[1])
TRAINER = ROOT / "trainer"
STATE = ROOT / "state"
SSH_KEY = STATE / "t64_oneoff_ed25519"


def base_opts() -> list[str]:
    return ["-i", str(SSH_KEY), "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=10"]


def opts(port: int) -> list[str]:
    return base_opts() + ["-p", str(port)]


def live() -> dict:
    return json.loads((STATE / "live.json").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--restart", action="store_true")
    ap.add_argument("--arm", default="d512e10")
    ap.add_argument("--schedule", default="fade")
    ap.add_argument("--fade-start", type=float, default=0.2)
    ap.add_argument("--fade-end", type=float, default=0.6)
    a = ap.parse_args()
    pod = live()
    host, port = pod["host"], pod["port"]

    tar = ROOT / "bundle" / "code.tar"
    with tarfile.open(tar, "w") as tf:
        tf.add(TRAINER / "experiments", arcname="experiments",
               filter=lambda ti: None if "__pycache__" in ti.name else ti)
        tf.add(TRAINER / "scripts", arcname="scripts",
               filter=lambda ti: None if "__pycache__" in ti.name else ti)
        tf.add(TRAINER / "tests", arcname="tests", filter=lambda ti: None if "__pycache__" in ti.name else ti)
        tf.add(TRAINER / "arms", arcname="arms")
        tf.add(TRAINER / "train_c2k_canonical.py", arcname="train_c2k_canonical.py")
        tf.add(ROOT / "pod" / "run_pod.sh", arcname="run_pod.sh")
    r = subprocess.run(["scp", *base_opts(), "-P", str(port), str(tar), f"root@{host}:/workspace/t64/code.tar"],
                       capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise SystemExit(f"scp failed: {r.stderr[:300]}")
    cmd = "cd /workspace/t64 && tar -xf code.tar -C code && rm code.tar && echo CODE_OK"
    if a.restart:
        cmd = ("pkill -f train_c2k_canonical; sleep 3; " + cmd +
               f" && cd /workspace/t64/code && export PYTHONPATH=/workspace/t64/code OMP_NUM_THREADS=8 "
               f"TORCHINDUCTOR_CACHE_DIR=/workspace/t64/inductor-cache && "
               f"setsid nohup python3 -u -m scripts.train_c2k_canonical --arch-json arms/{a.arm}.json "
               f"--mix-json /workspace/t64/data/mix-pod.json --val-bin /workspace/t64/data/val-all.bin "
               f"--out-dir /workspace/t64/run --batch 16 --accum 4 --ctx 512 --tokens 400000000 "
               f"--eval-every 100000000 --save-every-tokens 100000000 --ckpt-every-tokens 100000000 "
               f"--log-every 50 --compile --compile-mode default --schedule {a.schedule} "
               f"--fade-start {a.fade_start} --fade-end {a.fade_end} "
               f"> /workspace/t64/run/train.log 2>&1 < /dev/null & echo RESTARTED")
        cmd = ("rm -f /workspace/t64/run/exit_code /workspace/t64/run/progress.json; " + cmd)
    r = subprocess.run(["ssh", *opts(port), f"root@{host}", cmd], capture_output=True, text=True, timeout=180)
    print(r.stdout.strip(), r.stderr.strip()[:300])
    (STATE / "live.json").write_text(json.dumps({**pod, "code_pushed": time.strftime("%FT%T%z")}, indent=1))


if __name__ == "__main__":
    main()

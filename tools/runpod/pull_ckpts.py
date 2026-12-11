#!/usr/bin/env python3
"""Pull evals and checkpoints off a live pod as they appear (safe to run beside the driver).

  python3 tools/pull_ckpts.py --run runs/fade400m-d512e10-fade --once
  python3 tools/pull_ckpts.py --run runs/fade400m-d512e10-fade          # until the pod vanishes
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(os.environ.get("T64_RUNPOD_ROOT") or Path(__file__).resolve().parents[1])
STATE = ROOT / "state"
SSH_KEY = STATE / "t64_oneoff_ed25519"
ONCE = ("eval-step", "ckpt-", "engram-")           # immutable, large
LIVE = ("progress.json", "metrics.json", "train.log", "exit_code", "pod_info.txt",
        "unit.log", "run_meta.json", "driver.log", "tail.txt")   # small, change or appear late


def base_opts() -> list[str]:
    return ["-i", str(SSH_KEY), "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=10"]


def ssh(port: int, cmd: str, timeout: int = 60) -> str:
    r = subprocess.run(["ssh", *base_opts(), "-p", str(port), f"root@{HOST}", cmd],
                       capture_output=True, text=True, timeout=timeout)
    return r.stdout


def pull(port: int, name: str, local: Path, timeout: int = 1800) -> bool:
    r = subprocess.run(["scp", *base_opts(), "-P", str(port), f"root@{HOST}:/workspace/t64/run/{name}",
                        str(local)], capture_output=True, text=True, timeout=timeout)
    return r.returncode == 0


def main():
    global HOST
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "runs" / "fade400m-d512e10-fade"))
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    pod = json.loads((STATE / "live.json").read_text())
    HOST, port = pod["host"], pod["port"]
    out = Path(a.run)
    out.mkdir(parents=True, exist_ok=True)
    while True:
        listing = ssh(port, "ls /workspace/t64/run/").split()
        for n in listing:
            local = out / n
            if n.startswith(ONCE):
                if local.exists() and local.stat().st_size > 0:
                    continue
                ok = pull(port, n, local)
                print(f"{time.strftime('%H:%M:%S')} {n} pulled={ok}", flush=True)
            elif n in LIVE:
                pull(port, n, local)
        if a.once:
            return
        if not ssh(port, "true"):
            print("pod unreachable; stop", flush=True)
            return
        time.sleep(60)


if __name__ == "__main__":
    main()

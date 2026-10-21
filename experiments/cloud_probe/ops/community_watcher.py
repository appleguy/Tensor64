#!/usr/bin/env python3
"""No-LLM watcher for opportunistic RunPod Community GPU studies (owner selectors 2026-10-20 18:3x, 2026-10-21 02:1x and ~13:0x).

Polls the public catalog, creates ONE Community pod when a target card is in stock at or below its price ceiling, requires a
direct 22/tcp mapping, runs the 100-step compiled probe twice plus a reliability watch, then (if the speed gate passes) the
named ladder arms, copies results back, and always deletes the pod. Hard caps are coded below; stdlib only.

  community_watcher.py --dry-run --once      # read the catalog, print the decision, create nothing
  community_watcher.py                       # live (needs the owner's restricted key at KEY_FILE)

Key scopes needed (owner creates it, removable): pods:read+write, catalog:read, billing:read. Nothing else.
Spec: https://api.runpod.io/v2/openapi.json (public). State: /Volumes/NVM/AI Agent Runtime/state/runpod/.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

STATE = Path("/Volumes/NVM/AI Agent Runtime/state/runpod")
KEY_FILE = STATE / "api_key"
SSH_KEY = STATE / "t64_oneoff_ed25519"
SPEND_FILE = STATE / "community_spend.json"
LOG_FILE = STATE / "community_watcher.log"
LAUNCH_LOG = STATE / "launch_log.jsonl"
WORK = Path("/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/cloud_ladder")
REPO_TAR = WORK / "repo.tar"
DATA_DIR = WORK / "ladder_data_650m"
RESULTS = WORK / "community_results"
OPS = Path(__file__).resolve().parent
API = "https://api.runpod.io/v2"
IMAGE = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"

# card id -> (price ceiling $/h, per-session cap $). Only the 4090 is live until its check passes; others via --also.
CEILING = {
    "NVIDIA GeForce RTX 4090": (0.34, 2.0),
    "NVIDIA RTX A5000": (0.20, 2.0),
    "NVIDIA GeForce RTX 3090": (0.15, 2.0),
    "NVIDIA GeForce RTX 5090": (0.44, 2.0),
    "NVIDIA GeForce RTX 5080": (0.39, 0.5),
    "NVIDIA RTX A6000": (0.27, 2.0),
}
PROBE_CAP_USD = 1.0         # the 4090 speed check ($1 cap, owner 10-20 18:3x)
TOTAL_CAP_USD = 10.0        # owner 10-21 02:1x "$10 total, max $2 per probe" (+ ladder arms, 10-21 selector)
MIN_CUDA = (12, 8)
SSH_WAIT_S = 150            # direct 22/tcp mapping must show within this or the pod is deleted
GATE_TOK_S = 250_000        # steady 4090 tok/s needed to continue to the arms (Secure measured 327.9k)
WATCH_MIN = 15              # reliability watch after the probe


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {msg}"
    print(line, flush=True)
    with LOG_FILE.open("a") as f:
        f.write(line + "\n")


def spend() -> dict:
    return json.loads(SPEND_FILE.read_text()) if SPEND_FILE.exists() else {"total_usd": 0.02, "sessions": []}


def add_spend(usd: float, note: str) -> None:
    s = spend()
    s["total_usd"] = round(s["total_usd"] + usd, 4)
    s["sessions"].append({"ts": time.strftime("%FT%T%z"), "usd": round(usd, 4), "note": note})
    SPEND_FILE.write_text(json.dumps(s, indent=1))


class Api:
    def __init__(self, key: str):
        self.key = key

    def call(self, method: str, path: str, body: dict | None = None):
        req = urllib.request.Request(API + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if raw else {})
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                return e.code, json.loads(raw)
            except Exception:
                return e.code, {"raw": raw[:300].decode("utf8", "replace")}
        except Exception as e:  # network blip: treat as no-stock, retry next poll
            return 0, {"error": str(e)}

    def catalog(self):
        return self.call("GET", "/catalog/gpus?include=AVAILABILITY&product=POD&cloud=COMMUNITY")

    def pods(self):
        return self.call("GET", "/pods")

    def pod(self, pid):
        return self.call("GET", f"/pods/{pid}")

    def delete(self, pid):
        return self.call("DELETE", f"/pods/{pid}")


def pick(cat: dict, targets: list[str]):
    """First target in stock at or below its ceiling with a CUDA >= 12.8 host. Returns (gpu_id, price, cuda_list) or None."""
    by_id = {g["id"]: g for g in cat.get("gpus", [])}
    for t in targets:
        g = by_id.get(t)
        if not g or g.get("availability") in (None, "NONE") or not g.get("community"):
            continue
        price = g["price"]["community"]
        if price > CEILING[t][0]:
            continue
        cuda = [c["version"] for c in g.get("cudaVersions", []) if c.get("available")
                and tuple(int(x) for x in c["version"].split(".")) >= MIN_CUDA]
        if cuda:
            return t, price, cuda
    return None


def sh(cmd: list[str], timeout: int, check=True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=check)


def ssh_opts() -> list[str]:
    return ["-i", str(SSH_KEY), "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=25", "-o", "ServerAliveInterval=30"]


def rssh(host, port, cmd, timeout=900, check=False):
    return sh(["ssh", *ssh_opts(), "-p", str(port), f"root@{host}", cmd], timeout, check)


def session(api: Api, gpu: str, price: float, cuda: list[str], arms: str, dry: bool) -> None:
    ceiling, cap = CEILING[gpu]
    name = f"t64-lead-community-{gpu.split()[-1].lower()}-{time.strftime('%Y%m%d-%H%M')}"
    body = {"name": name, "cloud": "COMMUNITY", "gpu": {"id": gpu, "count": 1, "allowedCudaVersions": cuda},
            "image": IMAGE, "disk": 40, "ports": ["22/tcp"], "startSsh": True}
    if dry:
        log(f"DRY-RUN would create {gpu} at ${price}/h (ceiling ${ceiling}) cuda={cuda}")
        return
    st, resp = api.call("POST", "/pods", body)
    if st not in (200, 201) or "id" not in resp:
        log(f"CREATE failed {st}: {str(resp)[:200]} (no stock or refused; nothing billed)")
        return
    pid, t0 = resp["id"], time.time()
    LAUNCH_LOG.open("a").write(json.dumps({"ts": time.strftime("%FT%T%z"), "event": "create", "pod": pid, "name": name, "gpu": gpu,
                                           "cloud": "COMMUNITY", "usd_per_h": price, "watcher": "community_watcher.py"}) + "\n")
    log(f"CREATED {pid} {gpu} ${price}/h")
    result = "created"
    try:
        host = port = None
        while time.time() - t0 < SSH_WAIT_S:
            st, p = api.pod(pid)
            d = (p.get("ssh") or {}).get("direct") if st == 200 else None
            if d and p.get("status") == "RUNNING":
                host, port = d["host"], d["port"]
                break
            time.sleep(8)
        if not host:
            result = "no direct 22/tcp within %ds" % SSH_WAIT_S
            return
        log(f"SSH direct {host}:{port}")
        for _ in range(12):  # sshd may lag the mapping
            if rssh(host, port, "true", 30).returncode == 0:
                break
            time.sleep(10)
        else:
            result = "sshd never answered"
            return
        env = {**os.environ, "RUNPOD_SSH_KEY": str(SSH_KEY)}
        r = subprocess.run([str(OPS / "ladder_stage.sh"), host, str(port), "community", str(REPO_TAR), str(DATA_DIR)],
                           capture_output=True, text=True, timeout=1800, env=env)
        (RESULTS / "stage.log").write_text(r.stdout + r.stderr)
        if r.returncode != 0:
            result = "stage failed"
            return
        deadline = t0 + 0.9 * cap / price * 3600
        rates = []
        for i in (1, 2):
            rssh(host, port, "cd /workspace/probe/repo && TORCHINDUCTOR_CACHE_DIR=/workspace/probe/inductor-cache "
                 "timeout 900 /workspace/probe/venv/bin/python -m experiments.cloud_probe.run_probe --data-dir /workspace/data "
                 f"--tokenizer /workspace/tokenizer --output-json /workspace/probe/results_run{i}.json > /workspace/probe_run{i}.log 2>&1", 1000)
            out = RESULTS / f"run{i}.json"
            sh(["scp", *ssh_opts(), "-P", str(port), f"root@{host}:/workspace/probe/results_run{i}.json", str(out)], 120, check=False)
            if out.exists():
                d = json.loads(out.read_text())
                steady = [t["step_tok_s"] for t in d["step_timings"] if 20 <= t["step"] <= 80]
                rates.append(statistics.median(steady))
                log(f"PROBE run{i} steady median {rates[-1]:.0f} tok/s gpu={d.get('gpu')}")
        if not rates:
            result = "probe produced no result"
            return
        watch_end = time.time() + WATCH_MIN * 60
        drops = 0
        while time.time() < watch_end and time.time() < deadline:
            if rssh(host, port, "nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv,noheader", 40).returncode != 0:
                drops += 1
            time.sleep(30)
        log(f"WATCH done drops={drops}")
        if min(rates) < GATE_TOK_S or drops:
            result = f"gate FAIL rates={rates} drops={drops}"
            return
        pod_cost = lambda: (time.time() - t0) / 3600 * price
        if pod_cost() > PROBE_CAP_USD:
            result = "probe cap reached"
            return
        if arms:
            rssh(host, port, "cd /workspace/probe/repo && nohup /workspace/probe/venv/bin/python -m experiments.cloud_probe.ladder_runner "
                 f"--arms {arms} > /workspace/ladder_runner.log 2>&1 < /dev/null &", 60)
            log(f"ARMS launched {arms}")
            while time.time() < deadline and spend()["total_usd"] + pod_cost() < TOTAL_CAP_USD:
                if rssh(host, port, "test -f /workspace/export/ALL_DONE", 40).returncode == 0:
                    break
                time.sleep(60)
            sh(["scp", "-r", *ssh_opts(), "-P", str(port), f"root@{host}:/workspace/export", str(RESULTS / "export")], 1800, check=False)
        result = f"ok rates={rates}"
    except Exception as e:  # always fall through to deletion
        result = f"exception {e!r}"
    finally:
        api.delete(pid)
        cost = (time.time() - t0) / 3600 * price
        add_spend(cost, f"{pid} {gpu} {result}")
        st, ps = api.pods()
        LAUNCH_LOG.open("a").write(json.dumps({"ts": time.strftime("%FT%T%z"), "event": "delete", "pod": pid, "reason": result,
                                               "approx_cost_usd": round(cost, 3)}) + "\n")
        log(f"DELETED {pid} cost~${cost:.3f} result={result}; pods now: {[x['id'] for x in ps.get('pods', [])] if st == 200 else st}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=120)
    ap.add_argument("--max-hours", type=float, default=24.0)
    ap.add_argument("--also", default="", help="comma list of extra card ids (owner-enabled after the 4090 check)")
    ap.add_argument("--arms", default="X0_ctrl_s1996", help="ladder arms to run after the gate ('' = probe only)")
    a = ap.parse_args()
    if not KEY_FILE.exists():
        sys.exit(f"no key at {KEY_FILE}: the owner places a restricted key there (pods r/w, catalog r, billing r)")
    RESULTS.mkdir(parents=True, exist_ok=True)
    api = Api(KEY_FILE.read_text().strip())
    targets = ["NVIDIA GeForce RTX 4090"] + [t for t in a.also.split(",") if t]
    for t in targets:
        assert t in CEILING, t
    end = time.time() + a.max_hours * 3600
    log(f"WATCH start targets={targets} dry={a.dry_run} spent=${spend()['total_usd']}")
    while time.time() < end:
        if spend()["total_usd"] >= TOTAL_CAP_USD:
            log("TOTAL CAP reached, stopping")
            return
        st, pods = api.pods()
        if st == 200 and pods.get("pods"):
            log(f"pod already exists {[p['id'] for p in pods['pods']]}: one pod at a time, skipping")
        else:
            st, cat = api.catalog()
            choice = pick(cat, targets) if st == 200 else None
            log(f"poll status={st} choice={choice}")
            if choice:
                session(api, *choice, a.arms, a.dry_run)
        if a.once:
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()

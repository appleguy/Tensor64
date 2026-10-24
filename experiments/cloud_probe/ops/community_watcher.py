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
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pod_lifecycle as pl

STATE = Path("/Volumes/NVM/AI Agent Runtime/state/runpod")
KEY_FILE = STATE / "api_key"
SSH_KEY = STATE / "t64_oneoff_ed25519"
SPEND_FILE = STATE / "community_spend.json"
LOG_FILE = STATE / "community_watcher.log"
LAUNCH_LOG = STATE / "launch_log.jsonl"
BAD_HOSTS = STATE / "bad_hosts.json"
ROUTINE_FAIL = ("nostock", "known bad host", "cuda init failed", "no direct 22/tcp", "sshd never answered", "dry")
BAD_HOST_COOLDOWN_S = 900   # 10-22: every 4090 offer landed on 38.65.239.56; do not re-roll the same host every poll
WORK = Path("/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/cloud_ladder")
REPO_TAR = WORK / "repo.tar"
DATA_DIR = WORK / "ladder_data_650m"
RESULTS = WORK / "community_results"
OPS = Path(__file__).resolve().parent
API = "https://api.runpod.io/v2"
IMAGE = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"

# card id -> (price ceiling $/h, per-session cap $). Only the 4090 is live until its check passes; others via --also.
CEILING = {
    "NVIDIA GeForce RTX 4090": (0.34, 5.0),   # per-pod cap $5: owner selector 10-22 ("Can raise per pod cap to $5")
    "NVIDIA RTX A5000": (0.20, 2.0),
    "NVIDIA GeForce RTX 3090": (0.25, 5.0),   # owner selector 10-22: "Add RTX 3090 to $0.25/h (Recommended)"
    "NVIDIA GeForce RTX 5090": (0.44, 2.0),
    "NVIDIA GeForce RTX 5080": (0.39, 0.5),
    "NVIDIA RTX A6000": (0.27, 2.0),
}
PROBE_CAP_USD = 1.0         # the 4090 speed check ($1 cap, owner 10-20 18:3x)
TOTAL_CAP_USD = 10.0        # owner 10-21 02:1x "$10 total, max $2 per probe" (+ ladder arms, 10-21 selector)
MIN_CUDA = (12, 8)
SSH_WAIT_S = 150            # direct 22/tcp mapping must show within this or the pod is deleted
GATE_TOK_S = 165_000        # sanity floor on the small d512 PROBE model (not the training workload): ~0.5x of the Secure 4090 reading 327.9k; owner 10-22: do not reject good pods
GATE_TOK_S_BY = {"NVIDIA GeForce RTX 3090": 90_000}  # ASSUMPTION 10-22: 3090 unmeasured; ~0.5x of an assumed ~0.55x-of-4090 reading; revise after its first probe
WATCH_MIN = 15              # reliability watch after the probe
CONN_CEILING = 0.70         # owner 2026-10-21 (connectivity pods: any Community GPU "at a good price"): up to $0.70/h
CONN_TOTAL_CAP = 3.0        # ... up to 3 h per pod and $3 total, inside the $10 cap
CONN_MAX_S = 3 * 3600
CONN_LOG = STATE / "connectivity_log.jsonl"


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


STATS = STATE / "price_stats.jsonl"
PEER = Path("/Volumes/NVM/AI Coding Projects/zagent/ops/fleet/zagent_peer.py")
STATS_MIN_GB = 16           # owner 10-21 20:0x: keep statistics on good prices and every GPU of interest (>= 16 GB, Community-capable)


def record_stats(cat: dict):
    """One JSONL line per catalog poll: {gpu id: [availability, community $/h, community maxCount]} for GPUs of interest."""
    g = {x["id"]: [x.get("availability"), x["price"]["community"], x["maxCount"]["community"]]
         for x in cat.get("gpus", []) if x.get("community") and x.get("memory", 0) >= STATS_MIN_GB and x.get("id") != "unknown"}
    with open(STATS, "a") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "gpus": g}) + "\n")


def summarize_stats():
    """Per GPU: polls, % of polls in stock (availability not NONE), price min/median/max seen while in stock, last time in stock."""
    import statistics
    rows = [json.loads(l) for l in open(STATS)] if STATS.exists() else []
    per = {}
    for r in rows:
        for gid, (av, price, _mx) in r["gpus"].items():
            d = per.setdefault(gid, {"n": 0, "in": 0, "p": [], "last": None})
            d["n"] += 1
            if av not in (None, "NONE"):
                d["in"] += 1; d["p"].append(price); d["last"] = r["ts"]
    print(f"{len(rows)} polls in {STATS}")
    print(f"{'gpu':58s} {'polls':>5s} {'%stock':>6s} {'min':>6s} {'med':>6s} {'max':>6s}  last in stock")
    for gid, d in sorted(per.items(), key=lambda kv: -kv[1]["in"] / kv[1]["n"]):
        p = d["p"]
        print(f"{gid[:58]:58s} {d['n']:5d} {100 * d['in'] / d['n']:5.1f}% "
              + (f"{min(p):6.2f} {statistics.median(p):6.2f} {max(p):6.2f}" if p else f"{'-':>6s} {'-':>6s} {'-':>6s}") + f"  {d['last'] or '-'}")


def notify(msg: str, dry: bool = False):
    """Wake the T64 training lead, t64-training (owner 10-21: a watcher that wakes me when a pod pops up). Guarded typing, never into an open owner draft."""
    if dry:
        return
    try:
        subprocess.run(["python3", str(PEER), "t64-training", "--message", "[watcher] " + msg, "--type-ok"], timeout=120, capture_output=True)
    except Exception as e:
        log(f"notify failed: {e}")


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


def pick_cheapest(cat: dict, ceiling: float):
    """Connectivity mode: the cheapest Community card in stock with a CUDA >= 12.8 host (image requirement). (id, price, cuda) or None."""
    best = None
    for g in cat.get("gpus", []):
        if not g.get("community") or g.get("availability") in (None, "NONE") or g.get("id") == "unknown":
            continue
        price = g["price"]["community"]
        cuda = [c["version"] for c in g.get("cudaVersions", []) if c.get("available")
                and tuple(int(x) for x in c["version"].split(".")) >= MIN_CUDA]
        if cuda and 0 < price <= ceiling and (best is None or price < best[1]):
            best = (g["id"], price, cuda)
    return best


def conn_spent() -> float:
    return sum(x["usd"] for x in spend()["sessions"] if " conn " in " " + x["note"])


def conn_test(host, port, pid, pod, gpu, price) -> str:
    """Direct ssh + 64 MB scp up/down with SHA-256 compare + nvidia-smi. Appends one record to CONN_LOG."""
    import hashlib
    blob = RESULTS / "conn_blob.bin"
    blob.write_bytes(os.urandom(64 << 20))
    want = hashlib.sha256(blob.read_bytes()).hexdigest()
    rec = {"ts": time.strftime("%FT%T%z"), "pod": pid, "gpu": gpu, "usd_per_h": price, "dc": pod.get("dataCenterId"),
           "cuda": pod.get("cudaVersion"), "host": host, "port": port}
    try:
        t = time.time()
        sh(["scp", *ssh_opts(), "-P", str(port), str(blob), f"root@{host}:/workspace/conn_blob.bin"], 600)
        rec["up_mb_s"] = round(64 / (time.time() - t), 1)
        got = rssh(host, port, "sha256sum /workspace/conn_blob.bin", 120).stdout.split()[0]
        back = RESULTS / "conn_back.bin"
        t = time.time()
        sh(["scp", *ssh_opts(), "-P", str(port), f"root@{host}:/workspace/conn_blob.bin", str(back)], 600)
        rec["down_mb_s"] = round(64 / (time.time() - t), 1)
        rec["sha_ok"] = got == want and hashlib.sha256(back.read_bytes()).hexdigest() == want
        rec["gpu_smi"] = rssh(host, port, "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader", 60).stdout.strip()
        rec["pass"] = rec["sha_ok"]
    except Exception as e:
        rec["pass"] = False
        rec["error"] = repr(e)[:300]
    CONN_LOG.open("a").write(json.dumps(rec) + "\n")
    return ("conn PASS " if rec["pass"] else "conn FAIL ") + json.dumps({k: rec.get(k) for k in ("up_mb_s", "down_mb_s", "sha_ok", "dc", "error")})


def sh(cmd: list[str], timeout: int, check=True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=check)


def ssh_opts() -> list[str]:
    return ["-i", str(SSH_KEY), "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=25", "-o", "ServerAliveInterval=30"]


def rssh(host, port, cmd, timeout=900, check=False):
    return sh(["ssh", *ssh_opts(), "-p", str(port), f"root@{host}", cmd], timeout, check)


def session(api: Api, gpu: str, price: float, cuda: list[str], arms: str, dry: bool, conn: bool = False) -> str:
    ceiling, cap = CEILING.get(gpu, (CONN_CEILING, CONN_TOTAL_CAP))
    name = f"t64-lead-community-{gpu.split()[-1].lower()}-{time.strftime('%Y%m%d-%H%M')}"
    body = {"name": name, "cloud": "COMMUNITY", "gpu": {"id": gpu, "count": 1, "allowedCudaVersions": cuda},
            "image": IMAGE, "disk": 40, "ports": ["22/tcp"], "startSsh": True}
    if dry:
        log(f"DRY-RUN would create {gpu} at ${price}/h (ceiling ${ceiling}) cuda={cuda} conn={conn}")
        return "dry"
    deadline_ts = time.time() + max(3600.0, float(cap) / max(price, 0.01) * 3600.0)
    pl.record_intent(
        pod_name=name,
        deadline_ts=deadline_ts,
        tool="community_watcher.py",
        meta={"gpu": gpu, "price": price, "conn": conn},
    )
    st, resp = api.call("POST", "/pods", body)
    if st not in (200, 201) or "id" not in resp:
        log(f"CREATE failed {st}: {str(resp)[:200]} (no stock or refused; nothing billed)")
        return "nostock"
    pid, t0 = resp["id"], time.time()
    pl.record_created(
        pod_name=name,
        pod_id=pid,
        deadline_ts=deadline_ts,
        tool="community_watcher.py",
        meta={"gpu": gpu, "price": price, "conn": conn},
    )
    LAUNCH_LOG.open("a").write(json.dumps({"ts": time.strftime("%FT%T%z"), "event": "create", "pod": pid, "name": name, "gpu": gpu,
                                           "cloud": "COMMUNITY", "usd_per_h": price, "watcher": "community_watcher.py"}) + "\n")
    log(f"CREATED {pid} {gpu} ${price}/h")
    result = "created"
    try:
        host = port = None
        p = {}
        while time.time() - t0 < SSH_WAIT_S:
            st, p = api.pod(pid)
            d = (p.get("ssh") or {}).get("direct") if st == 200 else None
            if d and p.get("status") == "RUNNING":
                host, port = d["host"], d["port"]
                break
            time.sleep(8)
        if not host:
            result = "no direct 22/tcp within %ds" % SSH_WAIT_S
            return result
        log(f"SSH direct {host}:{port}")
        bad = json.loads(BAD_HOSTS.read_text()) if BAD_HOSTS.exists() else {}
        if host in bad:
            result = f"known bad host {host} ({bad[host]})"
            return result
        for _ in range(12):  # sshd may lag the mapping
            if rssh(host, port, "true", 30).returncode == 0:
                break
            time.sleep(10)
        else:
            result = "sshd never answered"
            return result
        if conn:
            result = conn_test(host, port, pid, p, gpu, price)
            return result
        cu = rssh(host, port, "python3 -c 'import torch;print(torch.cuda.get_device_name(0))'", 120)
        if cu.returncode != 0:  # 21:31 and 21:44 10-21: host 38.65.239.56 'CUDA unknown error' after a 1.3 GB upload
            bad[host] = "torch.cuda init failed " + time.strftime("%FT%T%z")
            BAD_HOSTS.write_text(json.dumps(bad, indent=1))
            result = "cuda init failed on host " + host
            return result
        notify(f"USABLE Community pod {gpu} at ${price}/h on {host} (ssh + CUDA ok); staging the probe", dry)
        env = {**os.environ, "RUNPOD_SSH_KEY": str(SSH_KEY)}
        r = subprocess.run([str(OPS / "ladder_stage.sh"), host, str(port), "community", str(REPO_TAR), str(DATA_DIR)],
                           capture_output=True, text=True, timeout=1800, env=env)
        (RESULTS / "stage.log").write_text(r.stdout + r.stderr)
        if r.returncode != 0:
            result = "stage failed"
            return result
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
            return result
        watch_end = time.time() + WATCH_MIN * 60
        drops = 0
        while time.time() < watch_end and time.time() < deadline:
            if rssh(host, port, "nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv,noheader", 40).returncode != 0:
                drops += 1
            time.sleep(30)
        log(f"WATCH done drops={drops}")
        if min(rates) < GATE_TOK_S_BY.get(gpu, GATE_TOK_S) or drops:
            result = f"gate FAIL rates={rates} drops={drops}"
            return result
        pod_cost = lambda: (time.time() - t0) / 3600 * price
        if pod_cost() > PROBE_CAP_USD:
            result = "probe cap reached"
            return result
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
        return result
    except Exception as e:  # always fall through to deletion
        result = f"exception {e!r}"
    finally:
        pl.terminate_and_poll(api, pid, pod_name=name)
        cost = (time.time() - t0) / 3600 * price
        tag = "conn " if conn else ""
        add_spend(cost, f"{pid} {tag}{gpu} {result}")
        st, ps = api.pods()
        LAUNCH_LOG.open("a").write(json.dumps({"ts": time.strftime("%FT%T%z"), "event": "delete", "pod": pid, "reason": result,
                                               "approx_cost_usd": round(cost, 3)}) + "\n")
        log(f"DELETED {pid} cost~${cost:.3f} result={result}; pods now: {[x['id'] for x in ps.get('pods', [])] if st == 200 else st}")
    return result


def main():
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))  # so finally: deletes the pod
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=120)
    ap.add_argument("--max-hours", type=float, default=24.0)
    ap.add_argument("--also", default="", help="comma list of extra card ids (owner-enabled after the 4090 check)")
    ap.add_argument("--arms", default="X0_ctrl_s1996", help="ladder arms to run after the gate ('' = probe only)")
    ap.add_argument("--connectivity", action="store_true",
                    help="owner 10-21: take the cheapest Community GPU <= $0.70/h, prove direct ssh + hashed scp both ways, delete, exit on PASS; $3 cap")
    ap.add_argument("--summary", action="store_true", help="print price/stock statistics from price_stats.jsonl and exit (no key needed)")
    a = ap.parse_args()
    if a.summary:
        return summarize_stats()
    if not KEY_FILE.exists():
        sys.exit(f"no key at {KEY_FILE}: the owner places a restricted key there (pods r/w, catalog r, billing r)")
    RESULTS.mkdir(parents=True, exist_ok=True)
    api = Api(KEY_FILE.read_text().strip())
    targets = ["NVIDIA GeForce RTX 4090"] + [t for t in a.also.split(",") if t]
    for t in ([] if a.connectivity else targets):
        assert t in CEILING, t
    end = time.time() + a.max_hours * 3600
    log(f"WATCH start targets={targets} dry={a.dry_run} spent=${spend()['total_usd']}")
    while time.time() < end:
        if spend()["total_usd"] >= TOTAL_CAP_USD or (a.connectivity and conn_spent() >= CONN_TOTAL_CAP):
            log("CAP reached, stopping")
            return
        st, pods = api.pods()
        if st == 200 and pods.get("pods"):
            log(f"pod already exists {[p['id'] for p in pods['pods']]}: one pod at a time, skipping")
        else:
            st, cat = api.catalog()
            if st == 200:
                record_stats(cat)
            choice = (pick_cheapest(cat, CONN_CEILING) if a.connectivity else pick(cat, targets)) if st == 200 else None
            log(f"poll status={st} choice={choice}")
            if choice:
                res = session(api, *choice, a.arms, a.dry_run, conn=a.connectivity)
                if not str(res).startswith(ROUTINE_FAIL):  # owner 10-22: wake the lead only on a usable pod or a real result
                    notify(f"session ended: {res}", a.dry_run)
                if str(res).startswith(("known bad host", "cuda init failed")) and not a.once:
                    log(f"bad-host cooldown {BAD_HOST_COOLDOWN_S}s (the cheapest offer keeps landing on the same machine)")
                    time.sleep(BAD_HOST_COOLDOWN_S)
                if a.connectivity and str(res).startswith("conn PASS"):
                    log("CONNECTIVITY PROVEN, stopping (see connectivity_log.jsonl)")
                    return
        if a.once:
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()

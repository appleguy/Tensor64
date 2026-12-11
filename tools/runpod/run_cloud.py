#!/usr/bin/env python3
"""One command: rent the best tokens/$ community pod, prove it works, upload, train 400M
tokens of the fade-in arm, pull checkpoints, delete. Every attempt is in the ledger.

  python3 tools/run_cloud.py --schedule fade                      # auto-pick, run
  python3 tools/run_cloud.py --schedule fade --gpu "NVIDIA GeForce RTX 4090"
  python3 tools/run_cloud.py --probe-only                         # create+probe+delete
  python3 tools/run_cloud.py --status                             # live pod + progress
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("T64_RUNPOD_ROOT") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(ROOT / "tools"))
import runpod as rp  # noqa: E402

STATE = ROOT / "state"
BUNDLE = ROOT / "bundle"
RUNS = ROOT / "runs"
CHUNK = 8 << 20
PARALLEL = 6
REMOTE = "/workspace"
SSH_WAIT = 120          # seconds to a real 22/tcp mapping (150 s never rescued a stall either)
SSH_TRIES = 6


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with (STATE / "driver.log").open("a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {msg}\n")


def base_opts() -> list[str]:
    return ["-i", str(rp.SSH_KEY), "-o", "IdentitiesOnly=yes",
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
            "-o", "LogLevel=ERROR"]


def opts(port: int) -> list[str]:
    return base_opts() + ["-p", str(port)]


def rssh(host: str, port: int, cmd: str, timeout: int = 120, stdin=None) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", *opts(port), f"root@{host}", cmd], capture_output=True,
                          text=True, timeout=timeout, input=stdin)


def scp_up(host: str, port: int, local: Path, remote: str, timeout: int = 600) -> bool:
    r = subprocess.run(["scp", *base_opts(), "-P", str(port), str(local), f"root@{host}:{remote}"],
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        log(f"scp failed {local.name}: {r.stderr.strip()[:200]}")
    return r.returncode == 0


def scp_down(host: str, port: int, remote: str, local: Path, timeout: int = 1800) -> bool:
    local.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["scp", *base_opts(), "-P", str(port), f"root@{host}:{remote}", str(local)],
                       capture_output=True, text=True, timeout=timeout)
    return r.returncode == 0


# ---------------------------------------------------------------- probe
PROBE = r"""
set +e
echo "hostname=$(hostname)"
echo "egress_ip=$(curl -s -m 10 ifconfig.me || echo none)"
echo "machine_id=$(cat /etc/machine-id 2>/dev/null || cat /sys/class/dmi/id/product_uuid 2>/dev/null || echo none)"
echo "cpu=$(nproc) $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)"
echo "nvsmi=$(nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,compute_mode,ecc.mode.current --format=csv,noheader | head -1)"
echo "disk_avail_gb=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)"
python3 - <<'PY'
import json, time, os
out = {}
try:
    import torch
    out["torch"] = torch.__version__
    out["cuda"] = torch.version.cuda
    out["gpu"] = torch.cuda.get_device_name(0)
    p = torch.cuda.get_device_properties(0)
    out["sm"] = f"{p.major}.{p.minor}"
    out["mem_gib"] = round(p.total_memory / 2**30, 1)
    torch.backends.cuda.matmul.allow_tf32 = True
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    t0 = time.time()
    n = 20
    for _ in range(n):
        c = a @ b
    torch.cuda.synchronize()
    dt = time.time() - t0
    out["bf16_tflops"] = round(2 * 4096**3 * n / dt / 1e12, 1)
    out["matmul_ok"] = bool(torch.isfinite(c).all().item())
    out["torchvision"] = None
    try:
        import torchvision
        out["torchvision"] = torchvision.__version__
    except Exception as e:
        out["torchvision"] = f"absent"
    try:
        import triton
        out["triton"] = triton.__version__
    except Exception:
        out["triton"] = "absent"
    try:
        import numpy
        out["numpy"] = numpy.__version__
    except Exception:
        out["numpy"] = "absent"
except Exception as e:
    out["error"] = f"{type(e).__name__}: {e}"
print("PROBE_JSON " + json.dumps(out))
PY
echo "dl_mbps=$(curl -s -m 25 -o /dev/null -w '%{speed_download}' 'https://speed.cloudflare.com/__down?bytes=100000000' | awk '{printf "%.1f", $1*8/1e6}')"
"""


def probe(host: str, port: int, pod: dict) -> dict:
    # sshd can lag the mapping by a few seconds
    for i in range(SSH_TRIES):
        r = rssh(host, port, "true", timeout=30)
        if r.returncode == 0:
            break
        time.sleep(6)
    else:
        return {"ok": False, "why": "sshd never answered"}
    r = rssh(host, port, PROBE, timeout=180)
    out = {"raw": r.stdout[-4000:], "stderr": r.stderr[-1000:]}
    info = {}
    for line in r.stdout.splitlines():
        if line.startswith("PROBE_JSON "):
            info = json.loads(line[len("PROBE_JSON "):])
        elif "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    out["py"] = info
    out.update({"host": host, "port": port, "pod": pod["id"], "gpu": pod["gpu"],
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    with (STATE / "pod_identity.jsonl").open("a") as f:
        f.write(json.dumps(out) + "\n")
    why = []
    if not info or "error" in info:
        why.append(f"torch/cuda: {info.get('error', 'no probe json')}")
    elif not info.get("matmul_ok"):
        why.append("matmul not finite")
    cm = out.get("nvsmi") or ""
    if "Exclusive" in cm or "Prohibited" in cm:
        why.append(f"compute mode not Default ({cm})")
    try:
        if int(out.get("disk_avail_gb") or 0) < 5:
            why.append("disk < 5 GB")
    except ValueError:
        why.append("disk unknown")
    if not info.get("matmul_ok"):
        rp.mark_bad(f"{host}|{pod['gpu']}", f"probe fail {why}")
    out["ok"] = not why
    out["why"] = "; ".join(why)
    return out


def fingerprint(pod_json: dict) -> str:
    g = (pod_json.get("gpu") or {})
    mach = pod_json.get("machine") or {}
    return f"{g.get('id')}|cuda{(g.get('cudaVersion') or {}).get('version')}|mem{mach.get('memoryInGb')}|vcpu{pod_json.get('vcpuCount')}"


# ---------------------------------------------------------------- upload
def make_chunks() -> list[Path]:
    tar = BUNDLE / "bundle.tar"
    cdir = BUNDLE / "chunks"
    sha = hashlib.sha256(tar.read_bytes()).hexdigest()
    stamp = (BUNDLE / "bundle.sha256")
    if cdir.exists() and stamp.exists() and stamp.read_text().strip() == sha \
            and len(list(cdir.glob("c*"))) and sum(p.stat().st_size for p in cdir.glob("c*")) == tar.stat().st_size:
        return sorted(cdir.glob("c*"))
    if cdir.exists():
        for p in cdir.glob("c*"):
            p.unlink()
    cdir.mkdir(exist_ok=True)
    with tar.open("rb") as f:
        i = 0
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            (cdir / f"c{i:04d}").write_bytes(b)
            i += 1
    stamp.write_text(sha + "\n")
    return sorted(cdir.glob("c*"))


def upload(host: str, port: int) -> tuple[bool, float]:
    chunks = make_chunks()
    total = sum(p.stat().st_size for p in chunks)
    t0 = time.time()

    def one(p: Path) -> bool:
        with p.open("rb") as f:
            r = subprocess.run(["ssh", *opts(port), f"root@{host}",
                                f"dd of={REMOTE}/bundle.tar.part{p.name} bs=1M status=none"],
                               stdin=f, capture_output=True, timeout=900)
        return r.returncode == 0

    def push(items, workers):
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            return [bool(x) for x in ex.map(one, items)]

    oks = push(chunks, PARALLEL)
    missing = [c for c, ok_ in zip(chunks, oks) if not ok_]
    if missing:
        log(f"retry {len(missing)}/{len(chunks)} chunks")
        oks2 = push(missing, max(1, PARALLEL // 2))
        missing = [c for c, ok_ in zip(missing, oks2) if not ok_]
    if missing:
        log(f"upload failed for {len(missing)} chunks")
        return False, 0.0
    dt = time.time() - t0
    mbps = total / dt / 1e6
    log(f"uploaded {total/1e6:.0f} MB in {dt:.0f}s ({mbps:.1f} MB/s)")
    r = rssh(host, port, f"cd {REMOTE} && cat bundle.tar.part* > bundle.tar && sha256sum bundle.tar | cut -d' ' -f1", timeout=600)
    remote_sha = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    local_sha = (BUNDLE / "bundle.sha256").read_text().split()[0]
    if remote_sha != local_sha:
        log(f"bundle sha mismatch remote={remote_sha[:12]} local={local_sha[:12]}")
        return False, mbps
    log("bundle sha256 ok")
    return True, mbps


def unpack(host: str, port: int) -> bool:
    cmd = f"""
set -e
rm -rf {REMOTE}/t64/code {REMOTE}/t64/data
mkdir -p {REMOTE}/t64
tar -xf {REMOTE}/bundle.tar -C {REMOTE}/t64
cd {REMOTE}/t64/data
for f in *.zst; do zstd -d -q -f "$f" -o "${{f%.zst}}"; done
python3 - <<'PY'
import hashlib, json
m = json.load(open("/workspace/t64/data/MANIFEST.json"))
bad = []
for name, want in m["raw_sha256"].items():
    h = hashlib.sha256()
    with open(f"/workspace/t64/data/{{name}}", "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    if h.hexdigest() != want:
        bad.append(name)
print("RAW_OK" if not bad else "RAW_BAD " + ",".join(bad))
PY
rm -f {REMOTE}/bundle.tar.part* {REMOTE}/bundle.tar
chmod +x {REMOTE}/t64/code/run_pod.sh
"""
    r = rssh(host, port, cmd, timeout=900)
    if "RAW_OK" not in r.stdout:
        log(f"unpack failed: {r.stdout[-300:]} {r.stderr[-300:]}")
        return False
    return True


# ---------------------------------------------------------------- run + monitor
def start(host: str, port: int, arm: str, schedule: str, fade: tuple, watchdog_s: int) -> bool:
    cmd = (f"rm -rf {REMOTE}/t64/run; mkdir -p {REMOTE}/t64/run; "
           f"cd {REMOTE}/t64 && setsid nohup bash code/run_pod.sh {REMOTE}/t64/run {arm} {schedule} "
           f"{fade[0]} {fade[1]} {watchdog_s} > {REMOTE}/t64/run/driver.log 2>&1 < /dev/null & echo started")
    r = rssh(host, port, cmd, timeout=60)
    return "started" in r.stdout


def fetch(host: str, port: int, remote: str) -> str | None:
    r = rssh(host, port, f"cat {remote} 2>/dev/null", timeout=60)
    return r.stdout if r.returncode == 0 and r.stdout.strip() else None


def monitor(host: str, port: int, out: Path, deadline: float, pod: dict, pull_ckpt: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    seen_eval, seen_ckpt, last_tok, stalls = set(), set(), 0, 0
    tps_hist = []
    result = {"evals": [], "exit": None, "reason": "deadline"}
    while time.time() < deadline:
        prog = fetch(host, port, f"{REMOTE}/t64/run/progress.json")
        if prog:
            try:
                p = json.loads(prog)
                if p.get("tokens") != last_tok:
                    last_tok = p.get("tokens") or 0
                    stalls = 0
                    tps_hist.append(p.get("tok_s") or 0)
                    eta = (400e6 - last_tok) / max(1, p.get("tok_s") or 1) / 3600
                    log(f"{last_tok/1e6:6.0f}M loss={p.get('loss'):.4f} a={p.get('fade_alpha')} "
                        f"{p.get('tok_s'):.0f} tok/s eta={eta:.2f}h")
                else:
                    stalls += 1
            except Exception:
                pass
        else:
            stalls += 1
        ls = fetch(host, port, f"ls {REMOTE}/t64/run/ 2>/dev/null") or ""
        for name in ls.split():
            if name.startswith("eval-step") and name not in seen_eval:
                seen_eval.add(name)
                txt = fetch(host, port, f"cat {REMOTE}/t64/run/{name}")
                if txt:
                    (out / name).write_text(txt)
                    ev = json.loads(txt)
                    result["evals"].append(ev)
                    log(f"EVAL {name}: " + json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                                       for k, v in ev.items()}))
            if name.startswith("ckpt-") and name not in seen_ckpt:
                seen_ckpt.add(name)
                tag = name[len("ckpt-"):-3]
                ok1 = scp_down(host, port, f"{REMOTE}/t64/run/{name}", out / name)
                ok2 = scp_down(host, port, f"{REMOTE}/t64/run/engram-{tag}.pt", out / f"engram-{tag}.pt")
                log(f"checkpoint {tag} pulled={ok1 and ok2}")
        code = fetch(host, port, f"cat {REMOTE}/t64/run/exit_code 2>/dev/null")
        if code:
            result["exit"] = code.split()[0]
            result["reason"] = "finished" if result["exit"] == "0" else "trainer_error"
            log(f"trainer exit {result['exit']}")
            break
        st, pj = rp.call("GET", f"/pods/{pod['id']}")
        if st == 200 and pj.get("status") not in ("RUNNING", "STARTING"):
            result["reason"] = f"pod {pj.get('status')}"
            log(f"pod status {pj.get('status')}")
            break
        if stalls > 80:  # 20 min: the 400M final eval alone takes 13 min (524k-token set)
            result["reason"] = "stalled"
            log("no progress for 20 min")
            break
        time.sleep(15)
    for name in ("metrics.json", "train.log", "pod_info.txt", "exit_code", "unit.log", "driver.log"):
        scp_down(host, port, f"{REMOTE}/t64/run/{name}", out / name)
    if result["evals"]:
        result["final"] = result["evals"][-1]
    return result


def delete_pod(pod: dict) -> None:
    pid = pod["id"]
    hours = (time.time() - pod["created"]) / 3600
    cost = round(hours * (pod.get("usd_per_h") or 0), 4)
    ok = rp.delete(pid)
    absent = rp.gone(pid, timeout_s=240)
    rp.ledger({"event": "delete", "pod": pid, "gpu": pod["gpu"], "ok": ok, "absent": absent,
               "hours": round(hours, 3), "usd": cost})
    log(f"deleted {pid} ok={ok} absent={absent} {hours*60:.1f} min ${cost:.3f}")


def attempts_candidates(a) -> list[dict]:
    """Same card on up to `per_gpu` new hosts before dropping to the next card: the
    failure modes we hit (no 22/tcp, cuInit) are host-specific, not card-specific."""
    r = rp.ranked(a.cloud)
    if a.gpu:
        r = [x for x in r if x["id"] == a.gpu] + [x for x in r if x["id"] != a.gpu]
    out = []
    for x in r[:5]:
        out += [x] * max(1, a.per_gpu)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="")
    ap.add_argument("--cloud", default="COMMUNITY")
    ap.add_argument("--arm", default="d512e10")
    ap.add_argument("--schedule", default="fade")
    ap.add_argument("--fade-start", type=float, default=0.2)
    ap.add_argument("--fade-end", type=float, default=0.6)
    ap.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M"))
    ap.add_argument("--attempts", type=int, default=8)
    ap.add_argument("--per-gpu", type=int, default=3, help="hosts to try per card before the next card")
    ap.add_argument("--max-hours", type=float, default=3.5)
    ap.add_argument("--probe-only", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--disk", type=int, default=40)
    a = ap.parse_args()

    if a.status:
        pods = rp.cmd_pods()
        p = STATE / "current_pod.json"
        if p.exists():
            cur = json.loads(p.read_text())
            st, pj = rp.call("GET", f"/pods/{cur['id']}")
            print(json.dumps(pj if st == 200 else {"error": st}, indent=1)[:1500])
            d = (pj.get("ssh") or {}).get("direct") if st == 200 else None
            if d:
                print(fetch(d["host"], int(d["port"]), f"{REMOTE}/t64/run/progress.json"))
        return

    for pod in (json.loads((STATE / "current_pod.json").read_text()),) if (STATE / "current_pod.json").exists() else ():
        st, pj = rp.call("GET", f"/pods/{pod['id']}")
        if st == 200 and pj.get("status") in ("RUNNING", "STARTING"):
            raise SystemExit(f"a pod is already live: {pod['id']} ({pod['gpu']}); delete it or use --status")

    cands = attempts_candidates(a)
    if not cands:
        raise SystemExit("nothing in stock (or no cuda>=12.8 host)")
    log("candidates: " + ", ".join(f"{c['id'].split()[-1]} ${c['usd_per_h']}/h" for c in cands[:6]))
    run_dir = RUNS / f"{a.tag}-{a.arm}-{a.schedule}"
    run_dir.mkdir(parents=True, exist_ok=True)

    tried = 0
    for cand in cands:
        if tried >= a.attempts:
            break
        tried += 1
        name = f"t64-{a.tag}-{cand['id'].split()[-1].lower()}"
        pod = rp.cmd_create(argparse.Namespace(gpu=cand["id"], name=name, cloud=a.cloud, image=rp.IMAGE,
                                               disk=a.disk, cuda=",".join(cand["cuda"]), args=""))
        if not pod:
            continue
        try:
            host, port, pj = rp.wait_ssh(pod["id"], SSH_WAIT)
            if not host:
                fp = fingerprint(pj or {})
                rp.ledger({"event": "no_ssh", "pod": pod["id"], "gpu": pod["gpu"], "fingerprint": fp})
                rp.mark_bad(fp, "no direct 22/tcp")
                log(f"no direct 22/tcp in {SSH_WAIT}s ({fp})")
                continue
            pod["host"], pod["port"] = host, port
            (STATE / "current_pod.json").write_text(json.dumps(pod, indent=1))
            rp.ledger({"event": "ssh", "pod": pod["id"], "gpu": pod["gpu"], "host": host, "port": port})
            log(f"ssh {host}:{port}")
            if host in rp.bad_hosts():
                log(f"known bad host {host}")
                continue
            pr = probe(host, port, pod)
            if not pr["ok"]:
                log(f"probe FAIL: {pr['why']}")
                continue
            bf = pr["py"].get("bf16_tflops")
            log(f"probe OK {pr['py'].get('gpu')} bf16={bf} TFLOPS ssm={pr['py'].get('sm')} "
                f"torch={pr['py'].get('torch')} dl={pr.get('dl_mbps')} MB/s")
            if a.probe_only:
                (run_dir / "probe.json").write_text(json.dumps(pr, indent=1))
                return
            ok, mbps = upload(host, port)
            if not ok:
                continue
            if not unpack(host, port):
                continue
            rp.ledger({"event": "uploaded", "pod": pod["id"], "mbps": round(mbps, 1)})
            if not start(host, port, a.arm, a.schedule, (a.fade_start, a.fade_end),
                         int(a.max_hours * 3600)):
                log("start failed")
                continue
            log("training started")
            res = monitor(host, port, run_dir, time.time() + a.max_hours * 3600, pod)
            (run_dir / "result.json").write_text(json.dumps(res, indent=1))
            if res["reason"] == "finished" and res["exit"] == "0":
                log(f"DONE {json.dumps({k: v for k, v in (res.get('final') or {}).items() if k != 'samples'})[:400]}")
                return
            log(f"run ended: {res['reason']}")
        finally:
            delete_pod(pod)
            (STATE / "current_pod.json").unlink(missing_ok=True)
    log("all attempts used")


if __name__ == "__main__":
    main()

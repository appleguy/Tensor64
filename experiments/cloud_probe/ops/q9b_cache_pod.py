#!/usr/bin/env python3
"""Mac driver: one Community 4090 pod writes Qwen3.5-9B-Base teacher-cache chunks for B2-50-Q9B (ledger 95366060, rules R1-R6).

  q9b_cache_pod.py --dry-run          # build + hash the bundle, verify authority text and WRX chunk 0, print the create body; creates nothing
  q9b_cache_pod.py --live --nblocks 4 # poll the catalog, create ONE pod, setup, phase A (sentinel + chunk 0 check), R3, phase B, always delete

Authority = the owner's recorded selector option text (quoted in the ledger entry; re-checked here before every create) with a $40 total
cap (own spend file), 4090 Community <= $0.34/h and 3 h per pod. Reuses the community_watcher helpers; stdlib + the Mac anaconda numpy.
"""
from __future__ import annotations

import argparse
import os
import hashlib
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import community_watcher as cw  # noqa: E402
import pod_lifecycle as pl  # noqa: E402
from q9b_chunk_compare import compare  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
LEDGER = REPO / "docs/research_notes/ULTRA_DECISION_LEDGER.md"
AUTH_TEXT = ("Relaxes your 10-20 one-pod-at-a-time rule: up to two 4090 pods, plus one 80 GB pod (A100 $1.19/h or H100 $2.69/h) "
             "to try the Qwen3.5-35B-A3B bf16 teacher cache. Needs new untested tooling; up to $40 total; same public-data and delete-after rules.")
AUTH2_TEXT = ("Widens the pool: 4090 $0.34, 3090 $0.22, A5000 $0.16, 3090 Ti $0.27, A6000 $0.33, 5090 $0.69, L40 $0.69, RTX 6000 Ada $0.74, "
              "RTX PRO 5000 48 GB $0.82, A100 40 GB $1.00. CUDA 12.8+ hosts (was 13.2 only). Cheapest in stock first, 3 h per pod "
              "(max about $3 per pod), up to two pods, same delete-after and verify-every-chunk rules.")
PRIVATE = Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022")
PACKET = PRIVATE / "cache_writer_20261023"
PROJ = PRIVATE / "conditioning_audit_20261023/corrected_projection_20261023/CORRECTED_PROJECTION_P1.npy"
PROJ_SHA = "3e895319596c64cf4f9103f4dc1dc12d657c6421152291bad7a0a7894ddac255"
WORK = Path("/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/q9b_pod")
MIRROR = Path("/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/q9b_cache/chunks")
SPEND = cw.STATE / "q9b_pod_spend.json"
CAP_TOTAL, PRICE_CEIL, POD_HOURS = 40.0, 1.00, 3.0
MIN_GB, MIN_CUDA = 24, (12, 8)  # owner selector 10-23 19:2x: any 24 GB+ card up to $1/h, CUDA 12.8+ hosts
CODE = ["t64_cache_hf.py", "teacher_bpb.py", "tt_common.py"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def spent() -> float:
    return json.loads(SPEND.read_text())["total"] if SPEND.exists() else 0.0


def add(usd: float, note: str) -> None:
    d = json.loads(SPEND.read_text()) if SPEND.exists() else {"total": 0.0, "log": []}
    d["total"] = round(d["total"] + usd, 4)
    d["log"].append({"ts": time.strftime("%FT%T%z"), "usd": round(usd, 4), "note": note})
    SPEND.write_text(json.dumps(d, indent=1))


def check_authority() -> None:
    txt = LEDGER.read_text()
    if AUTH_TEXT not in txt or AUTH2_TEXT not in txt:
        sys.exit("authority text not found verbatim in the ledger: stop")
    cw.log(f"AUTHORITY re-read: '{AUTH_TEXT}' + '{AUTH2_TEXT}' | quoted price ceiling ${PRICE_CEIL}/h, total spent under it ${spent():.4f} of ${CAP_TOTAL}")


def build_bundle() -> Path:
    WORK.mkdir(parents=True, exist_ok=True)
    if sha(PROJ) != PROJ_SHA:
        sys.exit("projection sha mismatch")
    out = WORK / "bundle.tar"
    with tarfile.open(out, "w") as t:
        for name in ("PLAN.json", "SPEC_CANDIDATE_NOT_ADMITTED.json", "valid.npy", "canonical_logit_index.npy", "requests", "tools/t64_cache_tool.py"):
            if (PACKET / name).exists():
                t.add(PACKET / name, arcname=f"packet/{name}")
        t.add(PROJ, arcname="projection.npy")
        for c in CODE:
            t.add(REPO / "experiments/teacher_transfer_v1" / c, arcname=f"code/{c}")
    (WORK / "SHA256SUMS").write_text(f"{sha(out)}  bundle.tar\n")
    cw.log(f"BUNDLE {out} {out.stat().st_size / 1e6:.1f} MB sha {sha(out)[:12]}")
    return out


def block_ids(nblocks: int, size: int = 8) -> list[int]:
    ids = []
    for k in range(nblocks):  # R4: blocks descend from 152, ascending inside each block
        hi = 152 - k * size
        ids += list(range(hi - size + 1, hi + 1))
    return ids


def pull(host, port, rpath, lpath: Path, recursive=False):
    lpath.parent.mkdir(parents=True, exist_ok=True)
    return cw.sh(["scp", *(["-r"] if recursive else []), *cw.ssh_opts(), "-P", str(port), f"root@{host}:{rpath}", str(lpath)], 1800, check=False)


def verify_and_mirror(local: Path) -> list[str]:
    ok = []
    for npz in sorted(local.glob("chunk-*.npz")):
        meta = npz.with_suffix(".meta.json")
        m = json.loads(meta.read_text())
        if m.get("npz_sha256") and m["npz_sha256"] != sha(npz):
            cw.log(f"VERIFY FAIL sha {npz.name}")
            continue
        r = cw.sh(["python3", str(PACKET / "tools/t64_cache_tool.py"), "verify", str(PACKET / "PLAN.json"), str(local),
                   "--chunks", str(int(npz.stem.split("-")[1]))], 600, check=False)
        if r.returncode != 0:
            cw.log(f"VERIFY FAIL tool {npz.name}: {r.stdout[-200:]}{r.stderr[-200:]}")
            continue
        if not (MIRROR / npz.name).exists():
            for f in (npz, meta):
                (MIRROR / f.name).write_bytes(f.read_bytes())
        ok.append(npz.stem)
    return ok


# printed to the pod log before sshd starts; read with MCP stream-pod-logs when there is no 22/tcp (SKILL rule 3)
START_ID = ("echo T64ID host=$(hostname) egress=$(curl -s -m 6 ifconfig.me) gpus=$(nvidia-smi -L | tr '\\n' ';') "
            "drv=$(nvidia-smi --query-gpu=driver_version,compute_mode --format=csv,noheader | tr '\\n' ';') ts=$(date +%FT%T)")
SSH_WAIT_S = int(os.environ.get("T64_SSH_WAIT_S", cw.SSH_WAIT_S))  # 10-23 21:3x: log of a "no 22/tcp" pod showed the image still being fetched at 3 min
LOG_GRACE_S = int(os.environ.get("T64_LOG_GRACE_S", "0"))
IDENTITY_LOG = cw.STATE / "pod_identity.jsonl"
PROBE = ("echo ENVCUDA=$(env | grep -i -E '^(CUDA|NVIDIA)' | tr '\\n' ' '); "
         "echo CUINIT=$(python3 -c \"import ctypes;print(ctypes.CDLL('libcuda.so.1').cuInit(0))\" 2>&1 | tail -1); "
         "echo DEVNODES=$(ls /dev/nvidia* 2>&1 | tr '\\n' ' '); echo MIG=$(nvidia-smi --query-gpu=mig.mode.current --format=csv,noheader); hostname; echo EGRESS=$(curl -s -m 8 ifconfig.me); nvidia-smi -L; "
         "nvidia-smi --query-gpu=driver_version,compute_mode,ecc.errors.uncorrected.aggregate.total,retired_pages.pending,clocks.max.sm --format=csv,noheader; "
         "python3 -c \"import torch,time;x=torch.randn(4096,4096,device='cuda');torch.cuda.synchronize();t=time.time();"
         "[x@x for _ in range(50)];torch.cuda.synchronize();print('MATMUL_OK',round(time.time()-t,3))\" 2>&1 | grep -E 'Error|error|MATMUL_OK' | head -4")


def host_identity(host, port) -> dict:
    r = cw.rssh(host, port, PROBE, 180)
    out = r.stdout or ""
    d = {"ssh_host": host, "raw": out[-600:], "matmul_ok": "MATMUL_OK" in out}
    for line in out.splitlines():
        if line.startswith("EGRESS="):
            d["egress_ip"] = line[7:].strip() or None
        elif line.count(",") >= 4 and "MiB" not in line and line[0].isdigit():
            f = [x.strip() for x in line.split(",")]
            d.update(driver=f[0], compute_mode=f[1], ecc_uncorrected=f[2], retired_pending=f[3], max_sm_clock=f[4])
        elif line.startswith("GPU 0"):
            d["gpu_name"] = line.split(" (UUID")[0]
    for line in out.splitlines():
        if line.startswith(("DEVNODES=", "MIG=", "ENVCUDA=", "CUINIT=")):
            k, v = line.split("=", 1)
            d[k.lower()] = v.strip()
    d.setdefault("hostname", next((l.strip() for l in out.splitlines() if l and "=" not in l and not l.startswith(("GPU", " ", "Runtime", "Trace"))), None))
    return d


def log_identity(d: dict) -> None:
    d = {"ts": time.strftime("%FT%T%z"), **d}
    IDENTITY_LOG.open("a").write(json.dumps(d) + "\n")
    cw.log("IDENTITY " + json.dumps({k: v for k, v in d.items() if k != "raw"}))


IMAGES = [cw.IMAGE, "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"]
FP_FILE = cw.STATE / "host_fingerprints.json"


def fingerprint(gpu: str, p: dict) -> str:
    """get-pod has no machine id; this is the finest host key available before a shell exists (owner 10-23 21:4x: track specific bad hosts, not card types)."""
    g = p.get("gpu") or {}
    return f"{gpu}|cuda{p.get('cudaVersion')}|mem{g.get('memory')}|vcpu{g.get('vcpuCount')}"


def fp_update(fp: str, ok: bool) -> dict:
    d = json.loads(FP_FILE.read_text()) if FP_FILE.exists() else {}
    e = d.setdefault(fp, {"stalls": 0, "ok": 0})
    e["ok" if ok else "stalls"] += 1
    e["last"] = time.strftime("%FT%T%z")
    FP_FILE.write_text(json.dumps(d, indent=1))
    return e


def fp_known_bad(fp: str) -> bool:
    d = json.loads(FP_FILE.read_text()) if FP_FILE.exists() else {}
    e = d.get(fp, {})
    return e.get("stalls", 0) >= 2 and e.get("ok", 0) == 0


ONLY_GPU = None  # --only-gpu: R3 needs the same silicon as the WRX reference chunks (10-24: A5000 vs 3090 top-1 identity 0.9902 < 0.999)
COOLDOWN_FILE = cw.STATE / "card_cooldown.json"
COOLDOWN_S = 20 * 60  # owner 10-24 02:2x: stop re-rolling the same broken machine; try the next-cheapest card type for a while


def fp_bad_identity(fp: str) -> bool:
    """A fingerprint probed at least twice (pod_identity.jsonl) with no matmul success is a bad machine profile: skip it 4 s after create, before any SSH wait."""
    n_ok = n_bad = 0
    ident = cw.STATE / "pod_identity.jsonl"
    for line in (ident.read_text().splitlines() if ident.exists() else []):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("fingerprint") == fp and r.get("matmul_ok") is not None:
            n_ok += bool(r["matmul_ok"])
            n_bad += not r["matmul_ok"]
    return n_ok == 0 and n_bad >= 2


def cooldown(gpu: str) -> None:
    d = json.loads(COOLDOWN_FILE.read_text()) if COOLDOWN_FILE.exists() else {}
    d[gpu] = time.time() + COOLDOWN_S
    COOLDOWN_FILE.write_text(json.dumps(d))


def cooling(gpu: str) -> bool:
    d = json.loads(COOLDOWN_FILE.read_text()) if COOLDOWN_FILE.exists() else {}
    return d.get(gpu, 0) > time.time()


def pick_card(cat: dict):
    """Cheapest Community card in stock: memory >= MIN_GB, price <= PRICE_CEIL, an available CUDA >= MIN_CUDA. (id, price, cuda list) or None."""
    best = None
    for g in cat.get("gpus", []):
        if not g.get("community") or g.get("availability") in (None, "NONE") or g.get("id") == "unknown" or (g.get("memory") or 0) < MIN_GB or cooling(g.get("id")) or (ONLY_GPU and g.get("id") != ONLY_GPU):
            continue
        price = g["price"]["community"]
        cuda = [c["version"] for c in g.get("cudaVersions", []) if c.get("available")
                and tuple(int(x) for x in c["version"].split(".")) >= MIN_CUDA]
        if cuda and 0 < price <= PRICE_CEIL and (best is None or price < best[1]):
            best = (g["id"], price, cuda)
    return best


def run_live(a) -> str:
    check_authority()
    if spent() >= CAP_TOTAL - 1.0:
        return "total cap reached"
    bundle = build_bundle()
    api = cw.Api(cw.KEY_FILE.read_text().strip())
    t_end = time.time() + a.max_wait_min * 60
    pick = None
    while time.time() < t_end:
        st, cat = api.catalog()
        if st == 200:
            pick = pick_card(cat)
            if pick:
                break
        pick = None
        time.sleep(120)
    if not pick:
        return "no 24 GB+ card <= $1.00/h with CUDA 12.8+ before max wait"
    gpu, price, cuda = pick
    check_authority()
    cw.log(f"CREATING {gpu} at ${price}/h (ceiling ${PRICE_CEIL}); per-pod cap {POD_HOURS} h = ${POD_HOURS * price:.2f}")
    # 10-23 21:5x: 3090 pods stall pulling the 1.0.3 image; alternate with the classic tag to test whether a more commonly cached image shortens time-to-mapping
    n_creates = sum('"event": "create"' in l for l in cw.LAUNCH_LOG.read_text().splitlines())
    image = IMAGES[n_creates % len(IMAGES)]
    cw.log(f"IMAGE {image}")
    body = {"name": f"t64-q9b-cache-{time.strftime('%Y%m%d-%H%M')}", "cloud": "COMMUNITY", "gpu": {"id": gpu, "count": 1, "minCudaVersion": "12.8"},
            "image": image, "disk": 100, "ports": ["22/tcp"], "startSsh": True,
            "cmd": ["bash", "-c", START_ID + "; exec /start.sh"]}
    pod_name = body["name"]
    deadline_ts = time.time() + POD_HOURS * 3600
    pl.record_intent(
        pod_name=pod_name,
        deadline_ts=deadline_ts,
        tool="q9b_cache_pod.py",
        meta={"gpu": gpu, "price": price, "image": image},
    )
    st, resp = api.call("POST", "/pods", body)
    if st not in (200, 201) or "id" not in resp:
        return f"create refused {st}: {str(resp)[:160]} (nothing billed; if a balance error, STOP and ask the owner)"
    pid, t0 = resp["id"], time.time()
    pl.record_created(
        pod_name=pod_name,
        pod_id=pid,
        deadline_ts=deadline_ts,
        tool="q9b_cache_pod.py",
        meta={"gpu": gpu, "price": price, "image": image},
    )
    cw.LAUNCH_LOG.open("a").write(json.dumps({"ts": time.strftime("%FT%T%z"), "event": "create", "pod": pid, "gpu": gpu, "usd_per_h": price, "image": image, "tool": "q9b_cache_pod.py"}) + "\n")
    result, got = "created", []
    try:
        host = port = None
        p = {}
        time.sleep(4)
        st, p = api.pod(pid)
        fp = fingerprint(gpu, p) if st == 200 else gpu
        wait_s = SSH_WAIT_S
        if fp_known_bad(fp) or fp_bad_identity(fp):
            log_identity({"pod": pid, "gpu": gpu, "usd_per_h": price, "fingerprint": fp, "outcome": "known bad host fingerprint, deleted at create"})
            cooldown(gpu)
            return (result := f"known bad host {fp}")
        cw.log(f"WAIT {wait_s}s for 22/tcp, host fingerprint {fp} registry {json.dumps(json.loads(FP_FILE.read_text()).get(fp)) if FP_FILE.exists() else None}")
        while time.time() - t0 < wait_s:
            st, p = api.pod(pid)
            d = (p.get("ssh") or {}).get("direct") if st == 200 else None
            if d and p.get("status") == "RUNNING":
                host, port = d["host"], d["port"]
                break
            time.sleep(8)
        if not host:  # no shell to probe: keep whatever get-pod says about the host (machine id, public IP, mappings) so repeats become countable
            keep = {k: p.get(k) for k in ("machineId", "publicIp", "portMappings", "costPerHr", "gpu", "status", "desiredStatus", "lastStatusChange", "ssh") if isinstance(p, dict)}
            log_identity({"pod": pid, "gpu": gpu, "usd_per_h": price, "outcome": "no direct 22/tcp", "get_pod": keep, "ssh_wait_s": wait_s, "fingerprint": fp, "t_waited_s": round(time.time() - t0)})
            if LOG_GRACE_S:  # lets the lead read the pod log via MCP stream-pod-logs before the delete
                (cw.STATE / "pending_logs.json").write_text(json.dumps({"pod": pid, "ts": time.strftime("%FT%T%z"), "grace_s": LOG_GRACE_S}))
                time.sleep(LOG_GRACE_S)
            fp_update(fp, False)
            return (result := "no direct 22/tcp")
        bad = json.loads(cw.BAD_HOSTS.read_text()) if cw.BAD_HOSTS.exists() else {}
        if host in bad and "|" not in host:  # legacy whole-IP block (38.65.239.56); newer entries are ip|fingerprint
            cooldown(gpu)
            return (result := f"known bad host {host}")
        if sum(k.startswith(host + "|") for k in bad) >= 2:  # two different machine profiles failed behind this IP (10-23: 3090 and 5090 at one site, cuInit 999)
            cooldown(gpu)
            return (result := f"known bad host site {host}")
        for _ in range(12):
            if cw.rssh(host, port, "true", 30).returncode == 0:
                break
            time.sleep(10)
        else:
            return (result := "sshd never answered")
        fp_update(fp, True)
        ident = host_identity(host, port)  # SKILL rule 3/4: identity for every pod; compute mode + 10 s matmul before any setup
        ident.update(fingerprint=fp, pod=pid, gpu=gpu, usd_per_h=price, t_mapping_s=round(time.time() - t0))
        log_identity(ident)
        bad_key = f"{ident.get('egress_ip')}|{fp}"
        if bad_key in bad or ident.get("egress_ip") in bad:
            cooldown(gpu)
            return (result := f"known bad host {bad_key}")
        if ident.get("compute_mode") not in (None, "Default") or not ident.get("matmul_ok"):
            for k in (bad_key,):  # one public IP can front several machines: key by IP + host fingerprint
                if k:
                    bad[k] = f"cuda/compute-mode fault {ident.get('compute_mode')} matmul_ok={ident.get('matmul_ok')} {time.strftime('%FT%T%z')}"
            cw.BAD_HOSTS.write_text(json.dumps(bad, indent=1))
            return (result := f"cuda init failed on {host}")
        cw.rssh(host, port, "mkdir -p /workspace/q9b", 60)
        for f in (bundle, WORK / "SHA256SUMS", Path(__file__).with_name("q9b_cache_pod_run.sh")):
            r = cw.sh(["scp", *cw.ssh_opts(), "-P", str(port), str(f), f"root@{host}:/workspace/q9b/"], 1800, check=False)
            if r.returncode:
                return (result := f"upload failed {f.name}")
        run = "bash /workspace/q9b/q9b_cache_pod_run.sh"
        for step, cmd, tmo in (("setup", f"{run} setup", 3600), ("phaseA", f"{run} phaseA", 2400)):
            r = cw.rssh(host, port, f"cd /workspace/q9b && {cmd} 2>&1 | tail -40", tmo)
            (WORK / f"{step}.log").write_text(r.stdout + r.stderr)
            if step == "setup" and "SETUP_DONE" not in r.stdout:
                return (result := "setup failed")
            if step == "phaseA" and "PHASEA_DONE" not in r.stdout:
                return (result := "phase A failed (sentinel/chunk 0)")
        pull(host, port, "/workspace/q9b/chunk0_check/chunk-000.npz", WORK / "chunk0_check/chunk-000.npz")
        c = compare(str(WORK / "chunk0_check/chunk-000.npz"), str(MIRROR / "chunk-000.npz"))
        cw.log(f"R3 chunk 0 vs WRX: {c}")
        if not c["ok"]:  # 10-23 wrx-lead: WRX chunks used the torch fallback (no fla kernels); retry chunk 0 without them before giving up
            r = cw.rssh(host, port, f"cd /workspace/q9b && {run} nofla 2>&1 | tail -20", 2400)
            pull(host, port, "/workspace/q9b/chunk0_check_nofla/chunk-000.npz", WORK / "chunk0_check_nofla/chunk-000.npz")
            c2 = compare(str(WORK / "chunk0_check_nofla/chunk-000.npz"), str(MIRROR / "chunk-000.npz")) if "NOFLA_DONE" in r.stdout else {"ok": False}
            cw.log(f"R3 retry without fused kernels: {c2}")
            if not c2["ok"]:
                return (result := f"R3 FAILED fused {c} / fallback {c2}; pod chunks discarded")
            cw.log("R3 passed only on the fallback path: phase B runs without fla (slower, R2-pure)")
        ids = block_ids(a.nblocks)
        cw.rssh(host, port, f"cd /workspace/q9b && nohup bash q9b_cache_pod_run.sh phaseB {' '.join(map(str, ids))} > phaseB.log 2>&1 < /dev/null &", 60)
        deadline = t0 + POD_HOURS * 3600 * 0.95
        while time.time() < deadline and spent() + (time.time() - t0) / 3600 * price < CAP_TOTAL:
            time.sleep(600)
            pull(host, port, "/workspace/q9b/chunks/", WORK / "pulled", recursive=True)
            got = verify_and_mirror(WORK / "pulled/chunks") if (WORK / "pulled/chunks").exists() else got
            fin = cw.rssh(host, port, "grep -c PHASEB_DONE /workspace/q9b/phaseB.log", 40)
            if fin.stdout.strip() == "1":
                break
        pull(host, port, "/workspace/q9b/chunks/", WORK / "pulled", recursive=True)
        got = verify_and_mirror(WORK / "pulled/chunks") if (WORK / "pulled/chunks").exists() else got
        result = f"ok chunks={got}"
        return result
    except BaseException as e:
        return (result := f"exception {e!r}")
    finally:
        pl.terminate_and_poll(api, pid, pod_name=body.get("name", ""))
        cost = (time.time() - t0) / 3600 * price
        add(cost, f"{pid} {gpu} {result}")
        cw.LAUNCH_LOG.open("a").write(json.dumps({"ts": time.strftime("%FT%T%z"), "event": "delete", "pod": pid, "reason": result, "approx_cost_usd": round(cost, 3)}) + "\n")
        cw.log(f"DELETED {pid} cost~${cost:.3f} result={result}; verified chunks {got}")


def main() -> int:
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))  # so finally: deletes the pod
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--live", action="store_true")
    ap.add_argument("--nblocks", type=int, default=4)
    ap.add_argument("--only-gpu", default=None, help="restrict pods to this catalog GPU id, e.g. 'NVIDIA GeForce RTX 3090'")
    ap.add_argument("--max-wait-min", type=int, default=120)
    a = ap.parse_args()
    global ONLY_GPU
    ONLY_GPU = a.only_gpu
    if a.dry_run:
        check_authority()
        b = build_bundle()
        self_c = compare(str(MIRROR / "chunk-000.npz"), str(MIRROR / "chunk-000.npz"))
        cw.log(f"DRY RUN ok: bundle {b.stat().st_size / 1e6:.1f} MB, R3 self-compare {self_c['ok']}, phase B ids {block_ids(a.nblocks)}, nothing created")
        return 0
    end = time.time() + a.max_wait_min * 60
    routine = ("no direct 22/tcp", "known bad host", "sshd never answered", "cuda init failed", "create refused", "no 24 GB+ card", "setup failed",
               "upload failed")
    while time.time() < end and spent() < CAP_TOTAL - 1.0:  # routine host/stock failures retry (each already billed and deleted); real failures stop
        a.max_wait_min = max(1, int((end - time.time()) / 60))
        r = str(run_live(a))
        cw.log("RESULT " + r)
        if not r.startswith(routine):
            break
        time.sleep(90)
    return 0


if __name__ == "__main__":
    sys.exit(main())

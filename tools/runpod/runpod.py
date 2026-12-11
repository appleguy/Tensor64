#!/usr/bin/env python3
"""RunPod REST v2 client for Tensor64 training: pick by tokens/$, create, probe, delete.

Key is read in-process from CREDENTIALS (never argv, never written to a pod).
Every create/delete appends to pod-ledger.jsonl.

  python3 tools/runpod.py gpus                 # catalog: stock, price, tokens/$ ranking
  python3 tools/runpod.py pods                 # live pods
  python3 tools/runpod.py pick --top 5         # ranked candidates
  python3 tools/runpod.py create --gpu "NVIDIA GeForce RTX 4090" --name t64-fade
  python3 tools/runpod.py delete --id <pod>
"""
from __future__ import annotations

import argparse
import json
import os
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("T64_RUNPOD_ROOT") or Path(__file__).resolve().parents[1])
STATE = ROOT / "state"
LEDGER = ROOT / "pod-ledger.jsonl"
BAD_HOSTS = STATE / "bad_hosts.json"
FINGERPRINTS = STATE / "fingerprints.json"
CREDENTIALS = Path("/Volumes/sNVM/Credentials/runpod-api-key.txt")
API = "https://api.runpod.io/v2"
IMAGE = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
SSH_KEY = STATE / "t64_oneoff_ed25519"
MIN_CUDA = (12, 8)

# Prior tok/s for THIS workload (144M params, batch 16, ctx 512, bf16 autocast +
# torch.compile default). Measured: 3070 = 29k on flux. Others are scaled from
# bf16 tensor throughput and corrected by the first pod measurement.
TOK_S = {
    "NVIDIA GeForce RTX 3070": 29_000,
    "NVIDIA GeForce RTX 3080": 45_000,
    "NVIDIA GeForce RTX 3080 Ti": 50_000,
    "NVIDIA GeForce RTX 3090": 55_000,
    "NVIDIA GeForce RTX 3090 Ti": 58_000,
    "NVIDIA GeForce RTX 4070 Ti": 55_000,
    "NVIDIA GeForce RTX 4080": 80_000,
    "NVIDIA GeForce RTX 4080 SUPER": 82_000,
    "NVIDIA GeForce RTX 4090": 120_000,
    "NVIDIA GeForce RTX 5080": 90_000,
    "NVIDIA GeForce RTX 5090": 150_000,
    "NVIDIA RTX A2000": 18_000,
    "NVIDIA RTX A4000": 30_000,
    "NVIDIA RTX A4500": 45_000,
    "NVIDIA RTX A5000": 55_000,
    "NVIDIA RTX A6000": 65_000,
    "NVIDIA RTX 4000 Ada Generation": 35_000,
    "NVIDIA RTX 5000 Ada Generation": 75_000,
    "NVIDIA RTX 6000 Ada Generation": 90_000,
    "Tesla V100-SXM2-16GB": 45_000,
    "NVIDIA L40": 90_000,
    "NVIDIA L40S": 95_000,
    "NVIDIA RTX PRO 5000 Blackwell": 110_000,
    "NVIDIA RTX PRO 6000 Blackwell Server Edition": 160_000,
    "NVIDIA RTX PRO 6000 Blackwell Workstation Edition": 150_000,
    "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition": 140_000,
    "NVIDIA H100 PCIe": 150_000,
    "NVIDIA H100 80GB HBM3": 170_000,
    "NVIDIA H100 NVL": 180_000,
    "NVIDIA H200": 190_000,
}
# Measured tok/s on a pod overrides the prior for that GPU id.
MEASURED = STATE / "measured_tok_s.json"


def key() -> str:
    return CREDENTIALS.read_text().strip()


def call(method: str, path: str, body: dict | None = None, timeout: int = 40):
    req = urllib.request.Request(
        API + path, method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {key()}", "Content-Type": "application/json"})
    ctx = ssl.create_default_context()
    if not ctx.get_ca_certs():
        ctx.load_verify_locations("/etc/ssl/cert.pem")
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw[:300].decode("utf8", "replace")}
    except Exception as e:
        return 0, {"error": str(e)}


def ledger(rec: dict) -> None:
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **rec}
    with LEDGER.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def bad_hosts() -> dict:
    return json.loads(BAD_HOSTS.read_text()) if BAD_HOSTS.exists() else {}


def mark_bad(key_: str, why: str) -> None:
    b = bad_hosts()
    b[key_] = f"{why} {time.strftime('%Y-%m-%dT%H:%M:%S%z')}"
    BAD_HOSTS.parent.mkdir(parents=True, exist_ok=True)
    BAD_HOSTS.write_text(json.dumps(b, indent=1))


def tok_s(gpu_id: str) -> int:
    m = json.loads(MEASURED.read_text()) if MEASURED.exists() else {}
    return int(m.get(gpu_id) or TOK_S.get(gpu_id) or 0)


def catalog(cloud: str = "COMMUNITY") -> dict:
    st, cat = call("GET", f"/catalog/gpus?include=AVAILABILITY&product=POD&cloud={cloud}")
    if st != 200:
        raise SystemExit(f"catalog failed: {st} {cat}")
    return cat


def candidates(cloud: str = "COMMUNITY", min_mem: int = 8, min_cuda: tuple = MIN_CUDA) -> list[dict]:
    out = []
    for g in catalog(cloud).get("gpus", []):
        if g.get("id") in (None, "unknown") or not g.get("community", cloud == "COMMUNITY"):
            continue
        price = g["price"].get("community" if cloud == "COMMUNITY" else "secure")
        if not price:
            continue
        cuda = [c["version"] for c in g.get("cudaVersions", []) if c.get("available")
                and tuple(int(x) for x in c["version"].split(".")) >= min_cuda]
        avail = g.get("availability")
        tps = tok_s(g["id"])
        out.append(dict(id=g["id"], mem=g.get("memory", 0), avail=avail, usd_per_h=price,
                        cuda=cuda, max_count=(g.get("maxCount") or {}).get("community" if cloud == "COMMUNITY" else "secure"),
                        tok_s=tps,
                        tok_per_usd=round(tps * 3600 / price) if tps else 0,
                        hours_400m=round(400e6 / tps / 3600, 2) if tps else None,
                        usd_400m=round(400e6 / tps / 3600 * price, 2) if tps else None))
    return out


def ranked(cloud: str = "COMMUNITY") -> list[dict]:
    c = [x for x in candidates(cloud) if x["avail"] not in (None, "NONE") and x["cuda"] and x["mem"] >= 8]
    return sorted(c, key=lambda x: -x["tok_per_usd"])


def cmd_gpus(a=None):
    print(f"{'gpu':46s} {'mem':>4s} {'stock':>6s} {'$/h':>6s} {'tok/s':>7s} {'tok/$':>9s} {'400M h':>7s} {'400M $':>7s} cuda")
    for x in sorted(candidates(), key=lambda x: x["usd_per_h"]):
        print(f"{x['id'][:46]:46s} {x['mem']:4d} {str(x['avail']):>6s} {x['usd_per_h']:6.2f} {x['tok_s']:7d} "
              f"{x['tok_per_usd']:9d} {x['hours_400m'] or 0:7.2f} {x['usd_400m'] or 0:7.2f} {','.join(x['cuda'])}")
    print("\nranked by tokens/$ (in stock, cuda>=12.8):")
    for x in ranked()[:10]:
        print(f"  {x['id'][:44]:44s} ${x['usd_per_h']:.2f}/h  ~{x['tok_s']} tok/s  "
              f"{x['tok_per_usd']}/$  ~{x['hours_400m']}h  ~${x['usd_400m']}  stock={x['avail']} max={x['max_count']}")


def cmd_pods(a=None):
    st, d = call("GET", "/pods")
    pods = d.get("pods", []) if st == 200 else []
    if not pods:
        print("no pods")
    for p in pods:
        ssh = ((p.get("ssh") or {}).get("direct") or {})
        print(f"{p['id']} {p.get('name')} status={p.get('status')} gpu={(p.get('gpu') or {}).get('id')} "
              f"ssh={ssh.get('host')}:{ssh.get('port')} cost=${p.get('costPerHr')}/h")
    return pods


def cmd_pick(a):
    r = ranked()
    if not r:
        print("nothing in stock with cuda>=12.8")
        return []
    for x in r[:a.top]:
        print(json.dumps(x))
    return r[:a.top]


def cmd_create(a):
    bad = bad_hosts()
    cuda = [c for c in (a.cuda.split(",") if a.cuda else []) if c]
    if not cuda:
        me = [x for x in candidates() if x["id"] == a.gpu]
        if not me:
            raise SystemExit(f"gpu not in catalog: {a.gpu}")
        cuda = me[0]["cuda"]
    body = {"name": a.name, "cloud": a.cloud, "image": a.image, "disk": a.disk,
            "ports": ["22/tcp"], "startSsh": True,
            "gpu": {"id": a.gpu, "count": 1, "allowedCudaVersions": cuda},
            "env": {"PUBLIC_KEY": (STATE / "t64_oneoff_ed25519.pub").read_text().strip()}}
    if a.args:
        body.update(json.loads(a.args))
    price = next((x["usd_per_h"] for x in candidates(a.cloud) if x["id"] == a.gpu), None)
    st, resp = call("POST", "/pods", body)
    if st not in (200, 201) or "id" not in resp:
        ledger({"event": "create_failed", "gpu": a.gpu, "http": st, "resp": resp})
        print(f"CREATE FAILED {st}: {json.dumps(resp)[:400]}")
        return None
    pid = resp["id"]
    pod = {"id": pid, "name": a.name, "gpu": a.gpu, "usd_per_h": price, "cloud": a.cloud,
           "created": time.time(), "cuda": cuda, "image": a.image, "disk": a.disk}
    (STATE / "current_pod.json").write_text(json.dumps(pod, indent=1))
    ledger({"event": "create", "pod": pid, **{k: v for k, v in pod.items() if k != "id"}})
    print(f"CREATED {pid} {a.gpu} ${price}/h cuda={cuda} name={a.name}")
    return pod


def wait_ssh(pid: str, deadline_s: int = 150, poll: int = 6):
    """Return (host, port, pod_json) as soon as the direct 22/tcp mapping exists, else None."""
    t0 = time.time()
    last = {}
    while time.time() - t0 < deadline_s:
        st, p = call("GET", f"/pods/{pid}")
        if st == 200:
            last = p
            d = (p.get("ssh") or {}).get("direct")
            if d and p.get("status") in ("RUNNING", "STARTING"):
                return d["host"], int(d["port"]), p
        time.sleep(poll)
    return None, None, last


def delete(pid: str) -> bool:
    st, resp = call("DELETE", f"/pods/{pid}")
    ok = st in (200, 204)
    ledger({"event": "delete", "pod": pid, "http": st, "ok": ok})
    return ok


def gone(pid: str, timeout_s: int = 180) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        st, d = call("GET", "/pods")
        if st == 200 and not any(p["id"] == pid for p in d.get("pods", [])):
            return True
        time.sleep(5)
    return False


def cmd_delete(a):
    print("deleted" if delete(a.id) else "delete FAILED")
    print("gone" if gone(a.id) else "STILL PRESENT")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("gpus"); s.set_defaults(f=cmd_gpus)
    s = sub.add_parser("pods"); s.set_defaults(f=cmd_pods)
    s = sub.add_parser("pick"); s.add_argument("--top", type=int, default=5); s.set_defaults(f=cmd_pick)
    s = sub.add_parser("create")
    s.add_argument("--gpu", required=True); s.add_argument("--name", required=True)
    s.add_argument("--cloud", default="COMMUNITY"); s.add_argument("--image", default=IMAGE)
    s.add_argument("--disk", type=int, default=40); s.add_argument("--cuda", default="")
    s.add_argument("--args", default="", help="extra create fields as a JSON object")
    s.set_defaults(f=cmd_create)
    s = sub.add_parser("delete"); s.add_argument("--id", required=True); s.set_defaults(f=cmd_delete)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()

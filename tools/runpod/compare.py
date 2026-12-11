#!/usr/bin/env python3
"""Side-by-side val CE: flux baseline (p400-d512e10) vs a pod run directory.

  python3 tools/compare.py --run runs/fade400m-d512e10-fade
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(os.environ.get("T64_RUNPOD_ROOT") or Path(__file__).resolve().parents[1])
BASE_DIR = "/mnt/d/t64/c2k-v2/p400-d512e10"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "flux"]


def pod_evals(run: Path) -> dict:
    out = {}
    for p in sorted(run.glob("eval-step*.json")):
        d = json.loads(p.read_text())
        out[d["tokens"]] = d
    return out


def base_evals() -> dict:
    r = subprocess.run(SSH + [f"ls {BASE_DIR}/eval-step*.json 2>/dev/null"], capture_output=True, text=True)
    out = {}
    for line in r.stdout.split():
        t = subprocess.run(SSH + [f"cat {line}"], capture_output=True, text=True).stdout
        if t.strip():
            d = json.loads(t)
            out[d["tokens"]] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "runs" / "fade400m-d512e10-fade"))
    a = ap.parse_args()
    pod = pod_evals(Path(a.run))
    base = base_evals()
    print(f"{'tokens':>12s} {'baseline 2loop':>15s} {'fade 2loop':>11s} {'delta':>8s} {'fade tok/s':>10s}")
    for tok in sorted(set(pod) | set(base)):
        b = (base.get(tok) or {}).get("val_ce_layout")
        f = (pod.get(tok) or {}).get("val_ce_layout")
        delta = f"{f - b:+.4f}" if (b is not None and f is not None) else "     -"
        fp = f"{f:.4f}" if f is not None else "-"
        bp = f"{b:.4f}" if b is not None else "-"
        rate = (pod.get(tok) or {}).get("tok_s", "")
        print(f"{tok/1e6:9.0f}M {bp:>15s} {fp:>11s} {delta:>8s} {rate:>10}")


if __name__ == "__main__":
    main()

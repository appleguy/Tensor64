#!/usr/bin/env python3
"""Compare Python and Rust locked-eval scan results on an isolated root."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", type=Path, required=True)
    ap.add_argument("--rust-binary", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--reuse-python", action="store_true", help="use an already-created Python baseline in the root")
    ap.add_argument("--python-seconds", type=float, help="baseline wall time when --reuse-python is used")
    a = ap.parse_args()
    a.scratch.mkdir(parents=True, exist_ok=True)
    outputs = ("locked_eval_hits.json", "build_manifest.json")
    if a.reuse_python:
        python_s = a.python_seconds
        python = {name: (a.root / name).read_bytes() for name in outputs}
    else:
        start = time.perf_counter()
        subprocess.run([str(a.python), str(REPO / "experiments/t64_quality/g2_locked_eval_v1.py"), str(a.root), str(a.tokenizer)], check=True)
        python_s = time.perf_counter() - start
        python = {name: (a.root / name).read_bytes() for name in outputs}
    start = time.perf_counter()
    run = subprocess.run([str(a.python), str(REPO / "experiments/t64_quality/rust/g2_locked_eval_rust_v1.py"), str(a.root), str(a.tokenizer),
                         "--binary", str(a.rust_binary), "--scratch", str(a.scratch), "--threads", str(a.threads)], check=True, text=True, capture_output=True)
    rust_s = time.perf_counter() - start
    after = {name: (a.root / name).read_bytes() for name in outputs}
    if python != after:
        raise AssertionError("locked-eval hits or build manifest differs byte-for-byte")
    manifest = json.loads(after["build_manifest.json"])
    report = {"schema": "t64-locked-eval-rust-parity-v1", "tokens": manifest["tokens"],
              "threads_python": 1, "threads_rust": a.threads, "python_wall_seconds": round(python_s, 3) if python_s is not None else None,
              "rust_wall_seconds": round(rust_s, 3),
              "speedup": round(python_s / rust_s, 3) if python_s is not None else None,
              "hits_manifest": "byte-identical", "scan": manifest["locked_eval"], "rust_stdout": run.stdout.strip()}
    (a.scratch / "locked_eval_parity_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, separators=(",", ":")))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare the opt-in Rust feature worker with Python on a bounded raw Parquet slice."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("T64_REPO", Path(__file__).resolve().parents[3]))
T64 = REPO / "experiments" / "t64_quality"


def run(command: list[str]) -> float:
    start = time.perf_counter()
    subprocess.run(command, check=True)
    return time.perf_counter() - start


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", type=Path, required=True)
    ap.add_argument("--rust-binary", type=Path, required=True)
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=3763)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("name", nargs="?", default="cosmopedia0")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=False)
    py_out = a.work / "python"; rust_out = a.work / "rust"
    py_out.mkdir(); rust_out.mkdir()
    base = ["--workers", str(a.workers), "--start-row", "0", "--end-row", str(a.rows), a.name, str(a.parquet)]
    py_s = run([str(a.python), str(T64 / "g1_screen_v1.py"), *base, str(py_out)])
    rust_s = run([str(a.python), str(T64 / "rust" / "g1_screen_rust_v1.py"), "--rust-binary", str(a.rust_binary), *base, str(rust_out)])
    py_jsonl = next(py_out.glob("*.jsonl")); rust_jsonl = next(rust_out.glob("*.jsonl"))
    py_counts = json.loads(next(py_out.glob("*.counts.json")).read_text())
    rust_counts = json.loads(next(rust_out.glob("*.counts.json")).read_text())
    if py_jsonl.name != rust_jsonl.name or py_jsonl.read_bytes() != rust_jsonl.read_bytes():
        raise AssertionError("G1 final JSONL differs byte-for-byte")
    py_counts.pop("seconds", None); rust_counts.pop("seconds", None)
    if py_counts != rust_counts:
        raise AssertionError("G1 screening counts or metadata differ")
    report = {"schema": "t64-g1-rust-parity-v1", "rows": a.rows, "workers": a.workers,
              "python_wall_seconds": round(py_s, 3), "rust_wall_seconds": round(rust_s, 3),
              "screen_speedup": round(py_s / rust_s, 3), "jsonl": "byte-identical", "counts": "equal except elapsed seconds",
              "kept": rust_counts["counts"].get("kept", 0), "examined": rust_counts["counts"].get("examined", 0)}
    (a.work / "parity_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, separators=(",", ":")))


if __name__ == "__main__":
    main()

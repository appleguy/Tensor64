#!/usr/bin/env python3
"""Compare Python and Rust G2 pass A and full pilot outputs on isolated directories."""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("T64_REPO", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(REPO / "experiments" / "t64_quality"))
import g2_dedup_v2 as reference


def run_full(src: Path, dst: Path, scratch: Path, files: list[str], workers: int, limit: int) -> dict:
    argv = ["g2_dedup_v2.py", str(src), str(dst), str(scratch), "--workers", str(workers), "--limit-rows", str(limit), *files]
    old = sys.argv
    try:
        sys.argv = argv
        reference.main()
    finally:
        sys.argv = old
    return json.loads((dst / "dedup_counts.json").read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit-rows", type=int, default=20000)
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()
    if not a.files:
        a.files = sorted(p.name for p in a.src.glob("*.jsonl"))
    if not a.files:
        raise SystemExit("no input JSONL files found")
    a.work.mkdir(parents=True, exist_ok=False)
    py_scratch = a.work / "py_scratch"; rust_scratch = a.work / "rust_scratch"
    py_scratch.mkdir(); rust_scratch.mkdir()
    args = [(str(a.src), str(py_scratch), name, a.limit_rows) for name in a.files]
    start = time.perf_counter()
    with ProcessPoolExecutor(a.threads) as pool:
        py_sizes = dict(pool.map(reference.pass_a, args))
    py_seconds = time.perf_counter() - start
    start = time.perf_counter()
    driver = Path(__file__).with_name("g2_rust_pass_a_v1.py")
    subprocess.run([sys.executable, str(driver), "--binary", str(a.binary), "--src", str(a.src), "--scratch", str(rust_scratch), "--threads", str(a.threads), "--limit-rows", str(a.limit_rows), *a.files], check=True)
    rust_seconds = time.perf_counter() - start
    if py_sizes != {name: int(len(np.load(py_scratch / f"{name}.npz")["ex"])) for name in a.files}:
        raise AssertionError("Python reference size mismatch")
    for name in a.files:
        with np.load(py_scratch / f"{name}.npz") as p, np.load(rust_scratch / f"{name}.npz") as r:
            for key in ("sig", "ex", "off"):
                if not np.array_equal(p[key], r[key]):
                    mismatch = int(np.flatnonzero(np.any(p[key] != r[key], axis=tuple(range(1, p[key].ndim))) if p[key].ndim > 1 else p[key] != r[key])[0])
                    raise AssertionError(f"{name} {key} differs at row {mismatch}")
    py_full_start = time.perf_counter()
    py_counts = run_full(a.src, a.work / "py_out", py_scratch, a.files, a.threads, a.limit_rows)
    py_full_seconds = time.perf_counter() - py_full_start
    rust_full_start = time.perf_counter()
    rust_driver = Path(__file__).with_name("g2_dedup_rust_v1.py")
    subprocess.run([sys.executable, str(rust_driver), "--binary", str(a.binary), "--threads", str(a.threads),
                    "--workers", str(a.threads), "--limit-rows", str(a.limit_rows), "--reuse-pass-a",
                    str(a.src), str(a.work / "rust_out"), str(rust_scratch), *a.files], check=True)
    rust_full_seconds = time.perf_counter() - rust_full_start
    rust_counts = json.loads((a.work / "rust_out" / "dedup_counts.json").read_text())
    for name in ("dropped.tsv", "pairs_sample.json", *a.files):
        if (a.work / "py_out" / name).read_bytes() != (a.work / "rust_out" / name).read_bytes():
            raise AssertionError(f"final output differs: {name}")
    number_fields = ("total", "exact_dropped", "minhash_dropped", "kept", "files", "unflagged_by_verify", "verify_hist_bins", "verify_hist_all", "verify_hist_unflagged", "fp_sample", "limit_rows", "verify_jaccard")
    for key in number_fields:
        if py_counts[key] != rust_counts[key]:
            raise AssertionError(f"dedup_counts mismatch at {key}")
    python_total_seconds = py_seconds + py_full_seconds
    rust_total_seconds = rust_seconds + rust_full_seconds
    report = {"schema": "t64-g2-rust-parity-v1", "documents": sum(py_sizes.values()), "files": len(a.files), "threads": a.threads,
              "python_pass_a_seconds": round(py_seconds, 3), "rust_pass_a_seconds": round(rust_seconds, 3),
              "pass_a_speedup": round(py_seconds / rust_seconds, 3), "pass_a_arrays": "byte-identical values: sig/ex/off",
              "python_full_seconds": round(py_full_seconds, 3), "rust_full_seconds": round(rust_full_seconds, 3),
              "python_total_seconds": round(python_total_seconds, 3),
              "rust_total_seconds": round(rust_total_seconds, 3),
              "downstream_speedup": round(py_full_seconds / rust_full_seconds, 3),
              "pipeline_speedup": round(python_total_seconds / rust_total_seconds, 3),
              "python_verify_lsh_seconds": py_counts["timings"]["lsh_s"], "rust_verify_lsh_seconds": rust_counts["timings"]["lsh_s"],
              "verify_lsh_speedup": round(py_counts["timings"]["lsh_s"] / max(0.001, rust_counts["timings"]["lsh_s"]), 3),
              "final_jsonl_dropped_pairs": "byte-identical", "dedup_count_fields": "equal", "counts": {k: py_counts[k] for k in number_fields}}
    (a.work / "parity_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, separators=(",", ":")))


if __name__ == "__main__":
    main()

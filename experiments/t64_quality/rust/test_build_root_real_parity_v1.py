#!/usr/bin/env python3
"""Run real-input Python/Rust root builds and fail on any SHA-256 mismatch.

All outputs must be placed in a fresh work directory. The ordered file list is
read from the frozen slice manifest prepared for the task.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def hashes(root: Path) -> dict[str, str]:
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise AssertionError(f"no output files in {root}")
    result = subprocess.run(["zhash", *(str(path) for path in files)], check=True, capture_output=True, text=True)
    mapped = {}
    for line in result.stdout.splitlines():
        digest, path = line.split("  ", 1)
        mapped[str(Path(path).relative_to(root))] = digest
    if set(mapped) != {str(path.relative_to(root)) for path in files}:
        raise AssertionError(f"zhash omitted files under {root}")
    return mapped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", type=Path, required=True)
    ap.add_argument("--rust-binary", type=Path, required=True)
    ap.add_argument("--final", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--registry", type=Path, required=True)
    ap.add_argument("--order", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--reuse-roots", action="store_true", help="hash already-built python_root/rust_root without rebuilding")
    a = ap.parse_args()
    if a.work.exists() and not a.reuse_roots:
        raise SystemExit(f"refusing to overwrite work path: {a.work}")
    files = [line.strip() for line in a.order.read_text().splitlines() if line.strip()]
    if not files:
        raise SystemExit("ordered input file list is empty")
    py_root = a.work / "python_root"
    rust_root = a.work / "rust_root"
    if a.reuse_roots:
        if not py_root.is_dir() or not rust_root.is_dir():
            raise SystemExit("--reuse-roots requires existing python_root and rust_root directories")
        py_seconds = rust_seconds = None
        py_stdout = rust_stdout = "reused existing roots"
        rust_stderr = "reused existing roots"
    else:
        a.work.mkdir(parents=True)
        env = os.environ.copy()
        env["RAYON_NUM_THREADS"] = str(a.threads)
        env["TOKENIZERS_PARALLELISM"] = "true"
        py_cmd = [str(a.python), str(REPO / "experiments/t64_quality/g2_build_root_v1.py"),
                  str(a.final), str(py_root), str(a.tokenizer), str(a.registry), *files]
        rust_cmd = [str(a.rust_binary), "build-root", str(a.final), str(rust_root),
                    str(a.tokenizer), str(a.registry), *files, "--threads", str(a.threads)]
        start = time.perf_counter()
        py = subprocess.run(py_cmd, cwd=REPO, env=env, check=True, capture_output=True, text=True)
        py_seconds = time.perf_counter() - start
        start = time.perf_counter()
        rust = subprocess.run(rust_cmd, cwd=REPO, env=env, check=True, capture_output=True, text=True)
        rust_seconds = time.perf_counter() - start
        py_stdout, rust_stdout = py.stdout.strip(), rust.stdout.strip()
        rust_stderr = rust.stderr.strip()
    py_hashes, rust_hashes = hashes(py_root), hashes(rust_root)
    differences = {
        name: {"python": py_hashes.get(name), "rust": rust_hashes.get(name)}
        for name in sorted(set(py_hashes) | set(rust_hashes))
        if py_hashes.get(name) != rust_hashes.get(name)
    }
    report = {
        "schema": "t64-root-real-parity-v1",
        "documents_requested": json.loads((a.final.parent / "slice_manifest.json").read_text())["documents"],
        "files": len(files),
        "threads": a.threads,
        "python_seconds": round(py_seconds, 3) if py_seconds is not None else None,
        "rust_seconds": round(rust_seconds, 3) if rust_seconds is not None else None,
        "speedup": round(py_seconds / rust_seconds, 3) if py_seconds and rust_seconds else None,
        "python_stdout": py_stdout,
        "rust_stdout": rust_stdout,
        "rust_stderr": rust_stderr,
        "python_sha256": py_hashes,
        "rust_sha256": rust_hashes,
        "differences": differences,
        "byte_identical": not differences,
    }
    (a.work / "parity_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, separators=(",", ":")))
    if differences:
        raise SystemExit(f"root SHA-256 mismatch: {sorted(differences)}")


if __name__ == "__main__":
    main()

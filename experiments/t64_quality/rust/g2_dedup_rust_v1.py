#!/usr/bin/env python3
"""Opt-in G2 pilot driver: Rust pass A + parallel Rust exact-Jaccard batch verification, Python orchestration/output oracle."""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

REPO = Path(os.environ.get("T64_REPO", Path(__file__).resolve().parents[3]))
T64 = REPO / "experiments" / "t64_quality"
sys.path.insert(0, str(T64))
import g2_dedup_v2 as reference

_BINARY: Path | None = None


def _native_pass_c(args):
    src, dst, name, limit, keep, base, canon_for = args
    payload = {
        "src": str(src), "dst": str(dst), "name": name,
        "limit_rows": int(limit), "base": int(base),
        "keep": [bool(value) for value in keep],
        "canon": [[int(pos), int(cluster)] for pos, cluster in sorted(canon_for.items())],
    }
    run = subprocess.run([str(_BINARY), "write-pass-c"], input=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                         check=True, text=True, encoding="utf-8", capture_output=True)
    result = json.loads(run.stdout.splitlines()[-1])
    return result["name"], result["kept"], result["dropped"], result["chars"]


class _RustAwareExecutor:
    """Keep pass-A's existing pool; send pass-C writes to parallel Rust workers."""

    def __init__(self, max_workers=None):
        self.max_workers = max_workers
        self.process_pool = None
        self.thread_pool = ThreadPoolExecutor(max_workers=max_workers)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.thread_pool.__exit__(*exc)
        if self.process_pool is not None:
            return self.process_pool.__exit__(*exc)
        return False

    def map(self, function, iterable):
        if function is _native_pass_c:
            return self.thread_pool.map(function, iterable)
        if self.process_pool is None:
            self.process_pool = ProcessPoolExecutor(max_workers=self.max_workers)
        return self.process_pool.map(function, iterable)


class _Client:
    def __init__(self, binary: Path, threads: int = 4):
        self.proc = subprocess.Popen([str(binary), "verify-batch", str(threads)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=None, text=True, encoding="utf-8", bufsize=1)

    def jaccard_batch(self, texts) -> list[float]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps({"pairs": texts}, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Rust verify-batch worker exited without a response")
        counts = json.loads(line)["counts"]
        if len(counts) != len(texts):
            raise RuntimeError("Rust verify-batch returned a mismatched response length")
        return [i / max(1, u) for i, u in counts]

    def close(self) -> None:
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        code = self.proc.wait()
        if code:
            raise subprocess.CalledProcessError(code, self.proc.args)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4, help="Rayon pass-A threads")
    ap.add_argument("--workers", type=int, default=4, help="Python output workers")
    ap.add_argument("--limit-rows", type=int, default=0)
    ap.add_argument("--write-from", type=int, default=0)
    ap.add_argument("--reuse-pass-a", action="store_true", help="use existing Rust-generated .npz arrays in scratch")
    ap.add_argument("src", type=Path); ap.add_argument("dst", type=Path); ap.add_argument("scratch", type=Path)
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()
    global _BINARY
    _BINARY = a.binary
    if not a.files:
        a.files = sorted(p.name for p in a.src.glob("*.jsonl"))
    if not a.files:
        raise SystemExit("no input JSONL files found")
    if a.reuse_pass_a:
        missing = [name for name in a.files if not (a.scratch / f"{name}.npz").is_file()]
        if missing:
            raise SystemExit(f"missing Rust pass-A scratch arrays: {missing[:3]}")
        pass_a_s = 0.0
    else:
        driver = Path(__file__).with_name("g2_rust_pass_a_v1.py")
        start = time.perf_counter()
        subprocess.run([sys.executable, str(driver), "--binary", str(a.binary), "--src", str(a.src), "--scratch", str(a.scratch),
                        "--threads", str(a.threads), "--limit-rows", str(a.limit_rows), *a.files], check=True)
        pass_a_s = time.perf_counter() - start
    client = _Client(a.binary, a.threads)
    old_batch = reference.jaccard_batch
    old_pass_c = reference.pass_c
    old_executor = reference.ProcessPoolExecutor
    reference.jaccard_batch = client.jaccard_batch
    reference.pass_c = _native_pass_c
    reference.ProcessPoolExecutor = _RustAwareExecutor
    old_argv = sys.argv
    try:
        sys.argv = ["g2_dedup_v2.py", str(a.src), str(a.dst), str(a.scratch), "--workers", str(a.workers),
                    "--limit-rows", str(a.limit_rows), "--write-from", str(a.write_from), *a.files]
        reference.main()
    finally:
        reference.jaccard_batch = old_batch
        reference.pass_c = old_pass_c
        reference.ProcessPoolExecutor = old_executor
        sys.argv = old_argv
        client.close()
    print(json.dumps({"schema": "t64-g2-rust-driver-v1", "pass_a_seconds": round(pass_a_s, 3),
                      "pass_a_threads": a.threads, "python_workers": a.workers}, separators=(",", ":")))


if __name__ == "__main__":
    main()

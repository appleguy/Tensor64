#!/usr/bin/env python3
"""Opt-in G2 pilot driver: Rust pass A + Rust exact-Jaccard shingle counts, Python orchestration/output oracle."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("T64_REPO", Path(__file__).resolve().parents[3]))
T64 = REPO / "experiments" / "t64_quality"
sys.path.insert(0, str(T64))
import g2_dedup_v2 as reference


class _Count:
    def __init__(self, value: int):
        self.value = value

    def __len__(self) -> int:
        return self.value


class _RustShingles:
    def __init__(self, client, text: str):
        self.client = client
        self.text = text
        self.cache: dict[int, tuple[int, int]] = {}

    def _pair(self, other: "_RustShingles") -> tuple[int, int]:
        found = self.cache.get(id(other))
        if found is not None:
            return found
        counts = self.client.counts(self.text, other.text)
        self.cache[id(other)] = counts
        other.cache[id(self)] = counts
        return counts

    def __and__(self, other: "_RustShingles") -> _Count:
        return _Count(self._pair(other)[0])

    def __or__(self, other: "_RustShingles") -> _Count:
        return _Count(self._pair(other)[1])


class _Client:
    def __init__(self, binary: Path):
        self.proc = subprocess.Popen([str(binary), "verify-shingles"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=None, text=True, encoding="utf-8", bufsize=1)

    def counts(self, a: str, b: str) -> tuple[int, int]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps({"a": a, "b": b}, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Rust verify-shingles worker exited without a response")
        value = json.loads(line)
        return int(value["intersection"]), int(value["union"])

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
    ap.add_argument("--reuse-pass-a", action="store_true", help="use existing Rust-generated .npz arrays in scratch")
    ap.add_argument("src", type=Path); ap.add_argument("dst", type=Path); ap.add_argument("scratch", type=Path)
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()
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
    client = _Client(a.binary)
    old_shingles = reference.shingles
    reference.shingles = lambda text: _RustShingles(client, text)
    old_argv = sys.argv
    try:
        sys.argv = ["g2_dedup_v2.py", str(a.src), str(a.dst), str(a.scratch), "--workers", str(a.workers),
                    "--limit-rows", str(a.limit_rows), *a.files]
        reference.main()
    finally:
        reference.shingles = old_shingles
        sys.argv = old_argv
        client.close()
    print(json.dumps({"schema": "t64-g2-rust-driver-v1", "pass_a_seconds": round(pass_a_s, 3),
                      "pass_a_threads": a.threads, "python_workers": a.workers}, separators=(",", ":")))


if __name__ == "__main__":
    main()

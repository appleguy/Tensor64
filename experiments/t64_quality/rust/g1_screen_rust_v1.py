#!/usr/bin/env python3
"""Opt-in G1 adapter: use persistent Rust feature workers, keep Python policy/output oracle."""
import atexit
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(os.environ.get("T64_REPO", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(REPO / "experiments" / "t64_quality"))
import g1_screen_v1 as reference
import policy_screen_pretrain_v1 as policy

_RUST_BINARY: str | None = None
_CLIENT: subprocess.Popen | None = None


def _rust_features(text: str) -> dict:
    if _CLIENT is None or _CLIENT.stdin is None or _CLIENT.stdout is None:
        raise RuntimeError("Rust policy feature worker was not initialized")
    _CLIENT.stdin.write(json.dumps(text, ensure_ascii=False) + "\n")
    _CLIENT.stdin.flush()
    response = _CLIENT.stdout.readline()
    if not response:
        raise RuntimeError("Rust policy feature worker exited without a response")
    return json.loads(response)


def _worker_init(*args) -> None:
    global _CLIENT
    skip, shard, only_persona, binary = args
    reference._init(skip, shard, only_persona)
    _CLIENT = subprocess.Popen([binary, "features"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               text=True, encoding="utf-8", bufsize=1)
    atexit.register(_CLIENT.terminate)
    policy.features = _rust_features


def main() -> None:
    global _RUST_BINARY
    if len(sys.argv) < 3 or sys.argv[1] != "--rust-binary":
        raise SystemExit("usage: g1_screen_rust_v1.py --rust-binary BINARY G1_ARGS...")
    _RUST_BINARY = str(Path(sys.argv[2]).resolve())
    sys.argv = ["g1_screen_v1.py", *sys.argv[3:]]
    pool = reference.mp.Pool

    def patched_pool(*args, initializer=None, initargs=(), **kwargs):
        return pool(*args, initializer=_worker_init, initargs=(*initargs, _RUST_BINARY), **kwargs)

    reference.mp.Pool = patched_pool
    try:
        reference.main()
    finally:
        reference.mp.Pool = pool


if __name__ == "__main__":
    main()

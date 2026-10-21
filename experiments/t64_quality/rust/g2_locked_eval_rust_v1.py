#!/usr/bin/env python3
"""Compatibility CLI for the native Rust locked-eval scan and finalizer."""
import argparse
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("tokenizer", type=Path)
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--family", default="general")
    ap.add_argument("--chunk", type=int, default=1 << 22)
    a = ap.parse_args()
    a.scratch.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        str(a.binary), "locked-eval", str(a.root), str(a.tokenizer),
        "--fixture", str(REPO / "experiments/t64_quality/eval_english_facts_128_v1.jsonl"),
        "--scratch", str(a.scratch), "--threads", str(a.threads),
        "--family", a.family, "--chunk", str(a.chunk),
    ], check=True)


if __name__ == "__main__":
    main()

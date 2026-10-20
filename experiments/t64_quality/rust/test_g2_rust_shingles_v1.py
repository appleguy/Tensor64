#!/usr/bin/env python3
"""Check Rust exact-Jaccard shingle counts against the Python oracle."""
import argparse
import json
import subprocess
from pathlib import Path

import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments" / "t64_quality"))
import g2_dedup_v2 as reference


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", type=Path, required=True)
    a = ap.parse_args()
    proc = subprocess.Popen([str(a.binary), "verify-shingles"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)
    cases = [
        ("", ""),
        ("one two three", "one two three"),
        ("one two three four five", "one two three four five"),
        ("Alpha_1 beta café δelta 𝟠", "alpha_1 beta café delta 8"),
        ("first second third fourth fifth sixth", "first second third fourth fifth seventh"),
        ("same same same same same same", "same same same same same same"),
    ]
    for left, right in cases:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps({"a": left, "b": right}, ensure_ascii=False) + "\n"); proc.stdin.flush()
        actual = json.loads(proc.stdout.readline())
        sa = reference.shingles(left); sb = reference.shingles(right)
        expected = {"intersection": len(sa & sb), "union": len(sa | sb)}
        if actual != expected:
            proc.kill(); raise AssertionError({"left": left, "right": right, "expected": expected, "actual": actual})
    proc.stdin.close()
    code = proc.wait(timeout=10)
    stderr = proc.stderr.read() if proc.stderr else ""
    if code:
        raise subprocess.CalledProcessError(code, proc.args, stderr=stderr)
    print(json.dumps({"schema": "t64-g2-rust-shingles-parity-v1", "cases": len(cases), "result": "passed", "rust": stderr.strip()}))


if __name__ == "__main__":
    main()

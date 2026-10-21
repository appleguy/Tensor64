#!/usr/bin/env python3
"""Check parallel Rust verify-batch against the Python oracle (values, order, chunk bounds)."""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments" / "t64_quality"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g2_dedup_v2 as reference
import g2_dedup_rust_v1 as adapter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", type=Path, required=True)
    a = ap.parse_args()
    base = [("", ""), ("one two three", "one two three"), ("Alpha_1 beta café δelta 𝟠", "alpha_1 beta café delta 8"),
            ("first second third fourth fifth sixth", "first second third fourth fifth seventh"),
            ("same same same same same same", "same same same same same same")]
    cases = [(f"{l} w{i % 7} x{i}", f"{r} w{i % 5}") for i in range(40) for l, r in base] + base
    expected = reference.jaccard_batch(cases)
    client = adapter._Client(a.binary, 3)
    try:
        actual = client.jaccard_batch(cases)
        assert client.jaccard_batch([]) == []
    finally:
        client.close()
    assert actual == expected, "Rust batch differs from Python oracle"
    # chunking: bounded, order-preserving, complete
    reference.VERIFY_BATCH_PAIRS = 7
    texts = {i: {"text": f"doc {i} " * 3} for i in range(30)}
    chunks = list(reference.verify_chunks(list(range(0, 30, 2)), {p: p + 1 for p in range(30)}, lambda i: texts[i]))
    assert all(len(c[0]) <= 7 for c in chunks) and [p for c in chunks for p in c[0]] == list(range(0, 30, 2))
    print(json.dumps({"schema": "t64-g2-rust-verify-batch-parity-v1", "cases": len(cases), "chunks": len(chunks), "result": "passed"}))


if __name__ == "__main__":
    main()

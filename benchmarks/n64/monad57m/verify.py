#!/usr/bin/env python3
"""Compare the host INT4 continuation with the FP32 continuation."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp32", type=Path, default=ROOT / "fp32_expected.json")
    parser.add_argument("--int4", type=Path, default=ROOT / "expected_c_int4.jsonl")
    args = parser.parse_args(argv)
    fp32 = json.loads(args.fp32.read_text(encoding="utf-8"))["generated_token_ids"]
    rows = [json.loads(line) for line in args.int4.read_text(encoding="utf-8").splitlines()]
    if len(rows) != len(fp32):
        raise ValueError(f"INT4 rows={len(rows)} but FP32 token count={len(fp32)}")
    for step, row in enumerate(rows):
        if row.get("step") != step or not isinstance(row.get("token_id"), int):
            raise ValueError(f"invalid INT4 record at step {step}")
        if not re.fullmatch(r"[0-9a-f]{8}", row.get("logit_crc32", "")):
            raise ValueError(f"invalid logit CRC at step {step}")
    actual = [row["token_id"] for row in rows]
    mismatches = [i for i, (a, b) in enumerate(zip(fp32, actual)) if a != b]
    first = mismatches[0] if mismatches else None
    print(
        f"INT4-vs-FP32 greedy: matches={len(fp32) - len(mismatches)}/{len(fp32)} "
        f"first_divergence={first} mismatch_count={len(mismatches)} "
        f"CRC_records={len(rows)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Compare cache-writer gold-token NLLs against a separate llama.cpp reference pass."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def rows(path: Path) -> dict[tuple[str, int], dict]:
    out = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["sample_id"], int(row["student_position"]))
        if key in out:
            raise ValueError(f"duplicate NLL row: {key}")
        out[key] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache_sidecar", type=Path)
    ap.add_argument("reference_jsonl", type=Path)
    ap.add_argument("--tolerance", type=float, default=1e-4)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    cache, ref = rows(a.cache_sidecar), rows(a.reference_jsonl)
    if set(cache) != set(ref):
        raise SystemExit(f"row-key mismatch: cache={len(cache)} reference={len(ref)}")
    max_abs, total = 0.0, 0.0
    for key, c in cache.items():
        r = ref[key]
        if int(c["gold_teacher_id"]) != int(r["gold_teacher_id"]):
            raise SystemExit(f"gold id mismatch at {key}")
        d = abs(float(c["teacher_gold_nll"]) - float(r["teacher_gold_nll"]))
        if not math.isfinite(d) or d > a.tolerance:
            raise SystemExit(f"teacher NLL mismatch at {key}: {d:.8g} > {a.tolerance}")
        max_abs = max(max_abs, d); total += d
    result = {"rows": len(cache), "tolerance_nats": a.tolerance, "max_abs_nll_difference_nats": max_abs,
              "mean_abs_nll_difference_nats": total / max(len(cache), 1), "status": "PASS"}
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if a.out: a.out.write_text(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()

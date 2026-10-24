#!/usr/bin/env python3
"""Choose batch sizes nearest a target normalized-byte budget per update."""

from __future__ import annotations

import argparse
import json
import math


def plan(bytes_per_update: int, bytes_per_token: float, seq_len: int = 256) -> dict[str, int | float]:
    if isinstance(bytes_per_update, bool) or not isinstance(bytes_per_update, int) or bytes_per_update <= 0:
        raise ValueError("bytes_per_update must be a positive integer")
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len <= 0:
        raise ValueError("seq_len must be a positive integer")
    if not math.isfinite(bytes_per_token) or bytes_per_token <= 0:
        raise ValueError("bytes_per_token must be finite and positive")
    tokens_per_sequence = int(seq_len)
    ideal_batch = bytes_per_update / (bytes_per_token * tokens_per_sequence)
    candidates = {max(1, math.floor(ideal_batch)), max(1, math.ceil(ideal_batch))}
    batch_size = min(candidates, key=lambda size: (abs(size * tokens_per_sequence * bytes_per_token - bytes_per_update), size))
    tokens = batch_size * tokens_per_sequence
    return {
        "batch_size": batch_size,
        "tokens_per_update": tokens,
        "realized_bytes_per_update": tokens * bytes_per_token,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bytes_per_token_16k", type=float)
    parser.add_argument("bytes_per_token_8k", type=float)
    parser.add_argument("--bytes-per-update", type=int, default=131_072)
    parser.add_argument("--seq-len", type=int, default=256)
    args = parser.parse_args(argv)
    results = {
        arm: plan(args.bytes_per_update, args.bytes_per_token_16k, args.seq_len)
        for arm in ("A2", "A3", "A9")
    }
    results["A0'"] = plan(args.bytes_per_update, args.bytes_per_token_8k, args.seq_len)
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

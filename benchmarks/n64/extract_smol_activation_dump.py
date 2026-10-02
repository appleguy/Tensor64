#!/usr/bin/env python3
"""Recover a complete FP32 layer output from T64BENCH activation log records."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np


RECORD = re.compile(
    r"T64BENCH,SMOL_ACTIVATION,layer=(\d+),offset=(\d+),count=(\d+),hex=([0-9a-f]+)"
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--seq-len", type=int, default=37)
    parser.add_argument("--hidden", type=int, default=576)
    args = parser.parse_args()

    log_bytes = args.log.read_bytes()
    expected_count = args.seq_len * args.hidden
    words = np.empty(expected_count, dtype="<u4")
    seen = np.zeros(expected_count, dtype=np.bool_)
    records = 0
    for line in log_bytes.decode("utf-8", errors="replace").splitlines():
        match = RECORD.search(line)
        if not match:
            continue
        layer, offset, count = map(int, match.group(1, 2, 3))
        encoded = match.group(4)
        if layer != args.layer:
            raise ValueError(f"unexpected output layer {layer}; expected {args.layer}")
        if len(encoded) != count * 8 or offset + count > expected_count:
            raise ValueError(f"malformed activation record at offset {offset}")
        if np.any(seen[offset:offset + count]):
            raise ValueError(f"duplicate activation values at offset {offset}")
        chunk = np.fromiter(
            (int(encoded[i:i + 8], 16) for i in range(0, len(encoded), 8)),
            dtype="<u4", count=count,
        )
        words[offset:offset + count] = chunk
        seen[offset:offset + count] = True
        records += 1

    if records == 0 or not np.all(seen):
        missing = int(np.count_nonzero(~seen))
        raise ValueError(f"activation dump is incomplete: {missing} of {expected_count} values missing")
    activations = words.view("<f4").reshape(args.seq_len, args.hidden)
    if not np.all(np.isfinite(activations)):
        raise ValueError("activation dump contains non-finite values")
    raw = activations.astype("<f4", copy=False).tobytes(order="C")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(raw)
    metadata = {
        "source_log": str(args.log.resolve()),
        "source_log_sha256": sha256(log_bytes),
        "layer_index": args.layer,
        "shape": list(activations.shape),
        "dtype": "little-endian IEEE754 FP32",
        "record_count": records,
        "values": expected_count,
        "bytes": len(raw),
        "max_abs": float(np.max(np.abs(activations))),
        "sha256": sha256(raw),
        "output": str(args.output.resolve()),
    }
    args.output.with_suffix(args.output.suffix + ".json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

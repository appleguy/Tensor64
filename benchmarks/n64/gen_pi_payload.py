#!/usr/bin/env python3
"""Generate a reproducible, high-entropy PI DMA source asset."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=1 << 20)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    remaining = args.size
    counter = 0
    with args.output.open("wb") as payload:
        while remaining:
            block = hashlib.sha256(b"Tensor64-PI-benchmark-v1" + counter.to_bytes(8, "big")).digest()
            chunk = block[:remaining]
            payload.write(chunk)
            remaining -= len(chunk)
            counter += 1


if __name__ == "__main__":
    main()

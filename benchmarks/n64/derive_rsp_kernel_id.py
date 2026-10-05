#!/usr/bin/env python3
"""Derive the stable Tensor64 ID for the deployed rsp_gemv_i4v kernel."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CONTRACT = "rsp_gemv_i4v;group_size=64;rows_in_simd_lanes;default_epilogue_off"


def stable_kernel_id(path: Path) -> str:
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    payload = {
        "kind": "kernel",
        "components": ["rsp_gemv_i4v", source_hash, CONTRACT],
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:24]
    return f"t64:kernel:v1:{digest}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "kernel",
        nargs="?",
        type=Path,
        default=Path("rsp/rsp_gemv_i4v.S"),
    )
    args = parser.parse_args()
    print(stable_kernel_id(args.kernel))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

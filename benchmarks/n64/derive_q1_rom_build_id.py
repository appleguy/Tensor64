#!/usr/bin/env python3
"""Deterministic, content-bound build identity for Q1 ROM telemetry.

The ID fingerprints the packed model, decoder/arena, firmware harness sources
and benchmark mode. It is not a post-build ROM hash; the compiler embeds it in
the ROM and the guest emits it in SRAM and debug telemetry.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUTS = (
    "Makefile",
    "bench.c",
    "t64_q1_decoder.c",
    "t64_q1_decoder.h",
    "t64_arena.c",
    "t64_arena.h",
    "hardware_telemetry.c",
    "rsp/rsp_gemv_i4v.S",
)


def derive(pack: Path, flags: tuple[str, ...]) -> str:
    if not pack.is_file():
        raise FileNotFoundError(f"Q1 packed weights not found: {pack}")
    h = hashlib.sha256(b"T64-Q1-CONTENT-BUILD-ID-v1\0")
    for name in INPUTS:
        h.update(name.encode() + b"\0")
        with (HERE / name).open("rb") as f:
            for data in iter(lambda: f.read(1024 * 1024), b""):
                h.update(data)
    h.update(b"packed-model\0")
    with pack.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    for flag in flags:
        h.update(b"flag\0" + flag.encode() + b"\0")
    return "t64rom1:" + h.hexdigest()[:24]


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("usage: derive_q1_rom_build_id.py MODEL_PACK [FLAG=VALUE ...]")
    print(derive(Path(sys.argv[1]).expanduser(), tuple(sys.argv[2:])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

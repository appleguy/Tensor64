#!/usr/bin/env python3
"""Fail-closed legacy runner; slice-02 physical acquisition uses t64-n64-runner."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROM = HERE / "rsp_multipos_q6_candidate.z64"


def digest_rom(rom: Path) -> str:
    if not rom.is_file() or rom.stat().st_size < 65536:
        raise RuntimeError("missing/short ROM; build with make -f Makefile.q6 all")
    return hashlib.sha256(rom.read_bytes()).hexdigest()


def run_physical(rom: Path, capture: Path, seconds: float, wait_lock: float) -> dict:
    del rom, capture, seconds, wait_lock
    raise RuntimeError(
        "physical acquisition is disabled for this legacy direct runner: it does not "
        "implement the slice-02 committed Tick prediction and run.json receipt contract; "
        "route any future run through t64-n64-runner after a valid prediction is registered"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="disabled; use the slice-02 runner after Tick registration")
    parser.add_argument("--capture", type=Path, help="retained only to give an actionable error for old invocations")
    parser.add_argument("--seconds", type=float, default=80, help=argparse.SUPPRESS)
    parser.add_argument("--wait-lock", type=float, default=300, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.execute:
        parser.error(
            "physical acquisition is disabled: this legacy direct runner lacks the "
            "slice-02 Tick/run.json contract; use t64-n64-runner only after a valid "
            "prediction is committed"
        )
    sha = digest_rom(ROM)
    if not args.execute:
        print("DRY_RUN_ONLY=1; NO_SC64_ACCESS")
        print(f"ROM={ROM} SHA256={sha}")
        return 0
    raise AssertionError("--execute should have been rejected before ROM inspection")


if __name__ == "__main__":
    raise SystemExit(main())

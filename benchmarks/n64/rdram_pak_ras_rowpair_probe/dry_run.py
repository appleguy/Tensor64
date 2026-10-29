#!/usr/bin/env python3
"""Offline preflight only. This wrapper deliberately has no physical execution mode."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true", help="always refused")
    parser.add_argument("--rom", type=Path)
    parser.add_argument("--build-receipt", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.execute:
        print("REFUSED: SCO-225 dry_run.py cannot upload or execute a ROM", file=sys.stderr)
        return 2
    if not args.dry_run:
        parser.error("only --dry-run is supported; physical execution is Lead-owned")
    if args.rom is None or args.build_receipt is None or args.output is None:
        parser.error("--dry-run requires --rom, --build-receipt, and --output")
    receipt = json.loads(args.build_receipt.read_text(encoding="utf-8"))
    runner = REPO / "scripts/run_rdram_probe_physical.py"
    command = [sys.executable, str(runner), "--rom", str(args.rom),
               "--expect-sha", receipt["rom_sha256"],
               "--done-prefix", "T64RAS,DONE,status=passed",
               "--output", str(args.output),
               "--build-receipt", str(args.build_receipt),
               "--offline-preflight"]
    print("OFFLINE ONLY: invoking committed runner preflight; no lock, USB, upload, or console access")
    return subprocess.run(command, cwd=REPO, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())

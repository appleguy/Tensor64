#!/usr/bin/env python3
"""Physical read-only SD experiment: fail-closed build-ID/telemetry acceptance.

Usage:
 python3 scripts/verify_i7_sd_physical.py --verify-only
 # AFTER a human-confirmed N64 CPU power-cycle/reset:
 python3 scripts/verify_i7_sd_physical.py --ack-physical-reset

NEVER issue an AUX command, cartridge reset, microSD write, or SRAM scrape
during the quiet interval. Staging (upload) is deliberately separate.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
ROM = ROOT / "benchmarks/n64/t64_i7_sd_attributed.z64"
ELF = ROOT / "benchmarks/n64/build_i7_sd_attributed_20261011/t64_i7_sd_attributed.elf"
HARNESS = ROOT / "scripts/sc64_physical_harness.py"
GUARD = ROOT / "scripts/check_upstream_main_only.sh"
OUT = Path(os.environ.get("T64_WORK", "/Volumes/NVM/AI Coding Projects/Tensor64-work")) / "physical-captures"
BUILD_ID_PATTERN = re.compile(rb"t64rom1:[0-9a-f]{24}")
REQUIRED_PROFILES = frozenset({
    "RDRAM_RND_512B", "RDRAM_RND_1KB", "RDRAM_RND_2KB",
    "RDRAM_RND_4KB", "RDRAM_SEQ_512B", "TOP2_ENGRAM_SIM_512B",
})


def verify_staged_files(rom: Path, elf: Path) -> dict:
    subprocess.run([str(GUARD)], cwd=ROOT, check=True)
    if not rom.is_file() or not elf.is_file():
        raise ValueError("Attributable ROM/ELF missing; build first, without altering media")
    content = rom.read_bytes()
    build_ids = {s.decode() for s in BUILD_ID_PATTERN.findall(content)}
    if len(build_ids) != 1:
        raise ValueError(f"ROM must have exactly one valid build ID: {sorted(build_ids)}")
    return {
        "rom_build_id": next(iter(build_ids)),
        "rom_sha256": hashlib.sha256(content).hexdigest(),
        "rom_bytes": len(content),
        "elf_path": str(elf),
    }


def accept_capture(folder: Path, expected: dict) -> dict:
    metadata = json.loads((folder / "capture.json").read_text())
    if metadata.get("telemetry_validation") != "validated-complete":
        raise ValueError("Physical SRAM is not a validated-complete capture")
    assoc = metadata.get("rom_telemetry_association", {})
    if assoc.get("verified") is not True or assoc.get("rom_build_id") != expected["rom_build_id"]:
        raise ValueError(f"ROM/guest provenance is NOT verified: {assoc}")
    if metadata.get("rom_sha256") != expected["rom_sha256"]:
        raise ValueError("Captured ROM SHA256 differs from staged build")
    rows = (folder / "telemetry.txt").read_text().splitlines()
    if not any(row.startswith("META,schema=23,") for row in rows):
        raise ValueError("Guest did not execute the schema-23 SD probe")
    if "STATUS,sd_geometry,validated" not in rows or "STATUS,sd_repeat_read,passed" not in rows:
        raise ValueError("Read-only card geometry/repeat-read guard was not validated")
    if "STATUS,sd_engram_probe,passed" not in rows or "T64BENCH,SD_ENGRAM_PROBES_DONE,1" not in rows:
        raise ValueError("SD probe incomplete or a read command failed")
    results = {}
    for row in rows:
        if not row.startswith("T64BENCH,SD_ENGRAM_STAT,"):
            continue
        attrs = dict(chunk.split("=", 1) for chunk in row.split(",")[2:])
        name = attrs["test"]
        if name in results:
            raise ValueError("Duplicate SD result profile")
        if int(attrs["trials"]) != 1000 or int(attrs["failures"]) != 0:
            raise ValueError(f"Unsuccessful SD commands for {name}")
        results[name] = {
            "p50_us": int(attrs["p50_us"]),
            "p95_us": int(attrs["p95_us"]),
            "p99_us": int(attrs["p99_us"]),
            "min_ticks": int(attrs["min_ticks"]),
            "max_ticks": int(attrs["max_ticks"]),
        }
    if set(results) != REQUIRED_PROFILES:
        raise ValueError(f"Missing/extra physical SD profiles: {sorted(set(results) ^ REQUIRED_PROFILES)}")
    return {
        "classification": "PHYSICAL_SC64_VERIFIED_BUILD_ID_READ_ONLY_SD",
        "rom_build_id": expected["rom_build_id"],
        "rom_sha256": expected["rom_sha256"],
        "capture_directory": str(folder),
        "physical_profile_count": len(results),
        "results": results,
        "limitations": [
            "On-media FAT/exFAT layout validated by MBR/BPB, not physical CSD capacity",
            "Two 4 KiB reads verified transfer repeatability, not card-groundtruth bytes",
            "Data fetched from existing filesystem regions read-only; no data was written",
            "Single capture is not a confidence interval or a measured generated-token runtime",
            "SD/PI concurrency and RSP compute were not included",
        ],
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--ack-physical-reset", action="store_true")
    p.add_argument("--quiet-seconds", type=float, default=65.0)
    args = p.parse_args()
    expected = verify_staged_files(ROM, ELF)
    print(json.dumps(expected, indent=2), flush=True)
    if args.verify_only:
        return 0
    if not args.ack_physical_reset:
        p.error("Physical CPU reset/power cycle must actually occur; staged ROM upload alone does NOT boot it")
    if args.quiet_seconds < 20 or args.quiet_seconds > 300:
        p.error("quiet interval must be 20..300 seconds")
    folder = OUT / ("i7-sd-" + datetime.now().astimezone().strftime("%Y%m%d-%H%M%S%z"))
    # No SC64 USB, AUX, SRAM, PI or debug transactions during the quiet period.
    time.sleep(args.quiet_seconds)
    subprocess.run([
        sys.executable, str(HARNESS), "capture",
        "--output-dir", str(folder),
        "--rom", str(ROM), "--elf", str(ELF),
        "--expansion-pak", "yes",
        "--notes", "Read-only SD probe after owner-confirmed CPU reset; build-ID strict",
    ], cwd=ROOT, check=True)
    result = accept_capture(folder, expected)
    report = folder / "acceptance.json"
    report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"PHYSICAL ACCEPTANCE NOT ESTABLISHED: {exc}", file=sys.stderr)
        raise SystemExit(2)

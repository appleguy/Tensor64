#!/usr/bin/env python3
"""Opt-in physical SC64 runner for RSP IMEM page-cost probe (b-rx1p.2)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ROM = HERE / "rsp_imem_dma_probe.z64"


def digest_rom(rom: Path) -> str:
    if not rom.is_file() or rom.stat().st_size < 65536:
        raise RuntimeError("missing/short ROM: build with make all before any console access")
    return hashlib.sha256(rom.read_bytes()).hexdigest()


def capture_lines(proc, fp, seconds: float) -> bool:
    if proc.stdout is None:
        raise RuntimeError("debug child has no stdout")
    deadline = time.monotonic() + seconds
    pending = b""
    while time.monotonic() < deadline:
        ready, _, _ = select.select([proc.stdout.fileno()], [], [], 0.25)
        if not ready:
            if proc.poll() is not None:
                break
            continue
        chunk = os.read(proc.stdout.fileno(), 4096)
        if not chunk:
            if proc.poll() is not None:
                break
            continue
        pending += chunk
        while b"\n" in pending:
            raw, pending = pending.split(b"\n", 1)
            line = raw.decode("utf-8", errors="replace") + "\n"
            fp.write(line)
            fp.flush()
            if "T64IMEM,DONE,ok=1" in line:
                return True
            if "T64IMEM,DONE,ok=0" in line or "RSP CRASH" in line:
                raise RuntimeError("physical guest failed; raw log retained")
    return False


def run_physical(rom: Path, capture: Path, seconds: float, wait_lock: float, expected_samples: int) -> dict:
    try:
        capture.expanduser().resolve().relative_to(ROOT.resolve())
    except ValueError:
        pass
    else:
        raise ValueError("physical capture must be outside the repository/worktree")

    sys.path.insert(0, str(ROOT / "scripts"))
    import sc64_live
    from sc64_lock import sc64_session, require_rom_status

    sc64_live.guard()
    sha = digest_rom(rom)
    require_rom_status(rom)
    capture.parent.mkdir(parents=True, exist_ok=True)
    with sc64_session("rsp-imem-dma-probe", wait_timeout=wait_lock,
                      hold_timeout=120, preflight_ping=True,
                      teardown_reboot=True) as session:
        port = sc64_live.choose_port()
        cp = sc64_live.deployer_cmd(port,
            ["upload", "--reboot", "--save-type", "sram", "--no-shadow", str(rom)],
            timeout=30)
        if cp.returncode:
            raise RuntimeError(f"SC64 upload failed (rc={cp.returncode}): {cp.stderr[-500:]}")
        child = None
        try:
            with capture.open("w", encoding="utf-8") as fp:
                fp.write("PHYSICAL-CONSOLE-CAPTURE; b-rx1p.2\n")
                fp.write("ROM_SHA256=" + sha + "\n")
                fp.flush()
                child = sc64_live.debug_process(port)
                if not capture_lines(child, fp, seconds):
                    raise RuntimeError("missing T64IMEM,DONE within capture deadline")
        finally:
            sc64_live.terminate_child(child)

    # Process and summarize
    lines = capture.read_text().splitlines()
    samples = [line for line in lines if line.startswith("T64IMEM,SAMPLE,")]
    if len(samples) != expected_samples or any(",ok=1" not in line for line in samples):
        raise RuntimeError(f"incomplete or failed sample capture: {len(samples)}/{expected_samples}; raw log retained")
    done_ok = any(line.strip() == "T64IMEM,DONE,ok=1" for line in lines)
    summary = {
        "evidence": "PHYSICAL-CONSOLE-CAPTURE",
        "rom_sha256": sha,
        "sample_count": len(samples),
        "done_ok": done_ok
    }
    out = capture.with_suffix(".summary.json")
    out.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true",
                        help="explicitly perform physical run (requires hardware approval)")
    parser.add_argument("--capture", type=Path, default=None,
                        help="required with --execute; choose a path outside the checkout")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--wait-lock", type=float, default=300)
    parser.add_argument("--expected-samples", type=int, default=2976,
                        help="use 928 for 21126dff, 992 for cdf892e9, 1440 for d19f8fd8")
    parser.add_argument("--rom", type=Path, default=ROM)
    args = parser.parse_args(argv)

    if not args.execute:
        print(f"DRY RUN PASS: rom={args.rom} sha256={digest_rom(args.rom)}")
        return 0
    if args.capture is None:
        raise ValueError("--capture is required when --execute is given")
    run_physical(args.rom, args.capture, args.seconds, args.wait_lock, args.expected_samples)
    return 0


if __name__ == "__main__":
    sys.exit(main())

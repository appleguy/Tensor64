#!/usr/bin/env python3
"""Opt-in paging probe launcher using the existing SC64 session implementation.

Without --execute this prints a plan and performs no console access. The Go
validator owns the shared log contract; this adapter only brackets one upload,
bounded raw capture and verified park under sc64_session.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT_ROM = Path("/Volumes/NVM/AI_Agent_Runtime/tmp/rsp-imem-paging-pro/rsp_imem_paging.z64")


def capture(proc, log, seconds: float) -> None:
    """Preserve exact bytes from our child and stop at any terminal page record."""
    if proc.stdout is None:
        raise RuntimeError("debug child has no stdout")
    pending = b""
    deadline = time.monotonic() + seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("guest completion deadline expired")
        ready, _, _ = select.select([proc.stdout.fileno()], [], [], remaining)
        if not ready:
            raise TimeoutError("guest completion deadline expired")
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            raise RuntimeError("debug child exited before DONE")
        log.write(chunk)
        log.flush()
        pending += chunk
        done = False
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            if len(line) > 1024 * 1024:
                raise RuntimeError("guest line exceeds limit")
            if any(marker in line for marker in
                   (b"RSP CRASH", b"T64BENCH,CRASH", b"T64PAGE,FAIL", b"T64PAGE,ERROR")):
                raise RuntimeError("guest crash/failure marker")
            if b"T64PAGE,DONE," in line:
                # Successful DONE fields/counts and trailing records are checked
                # by the Go validator, including an explicit ok=0 terminal.
                done = True
        if len(pending) > 1024 * 1024:
            raise RuntimeError("unterminated guest line exceeds limit")
        if done:
            return


def run(args) -> None:
    rom, out = args.rom.resolve(), args.out.resolve()
    if ROOT == out or ROOT in out.parents:
        raise ValueError("--out must be outside the checkout")
    if out.exists():
        raise ValueError("--out already exists; never overwrite a capture")
    if not rom.is_file() or rom.stat().st_size < 65536:
        raise ValueError("missing or suspiciously short ROM")
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= 180:
        raise ValueError("--seconds must be in (0,180]")
    if not math.isfinite(args.wait_lock) or not 0 <= args.wait_lock <= 300:
        raise ValueError("--wait-lock must be in [0,300]")
    digest = hashlib.sha256(rom.read_bytes()).hexdigest()
    if not args.execute:
        print("DRY_RUN_ONLY=1; NO_SC64_ACCESS")
        print(f"ROM={rom} SHA256={digest}")
        print(f"OUT={out} CAPTURE_SECONDS={args.seconds} WAIT_LOCK_SECONDS={args.wait_lock}")
        print("Add --execute for the authorized physical run; one session includes verified parking.")
        return

    # No hardware modules or operations are reached by a dry run.
    sys.path.insert(0, str(ROOT / "scripts"))
    import sc64_live as live
    from sc64_lock import (_park_backend, patch_workload_rom, record_uploaded_rom,
                           require_rom_status, sc64_session)
    from rom_readback_verify_v1 import require_session
    from t64_park_header import WORKLOAD_HEADER_MAGIC, WORKLOAD_HEADER_SIZE

    live.guard()
    require_rom_status(rom)
    out.mkdir(parents=True, exist_ok=False)
    source_rom, pinned_rom = out / "source.z64", out / "deployed.z64"
    shutil.copyfile(rom, source_rom)
    source_bytes = source_rom.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != digest:
        raise RuntimeError("ROM changed while pinning")
    # Preserve the exact standard workload stamp, then upload without a second
    # hidden restamp. The source and deployed identities remain distinct.
    prepared = patch_workload_rom(source_rom, rom_name=rom.stem, sha8=digest[:8])
    deployed_bytes = prepared.read_bytes()
    offset = source_bytes.find(WORKLOAD_HEADER_MAGIC)
    if offset < 0:
        if deployed_bytes != source_bytes:
            raise RuntimeError("ROM changed without a workload header")
    elif (offset + WORKLOAD_HEADER_SIZE > len(source_bytes)
          or len(deployed_bytes) != len(source_bytes)
          or deployed_bytes[:offset] != source_bytes[:offset]
          or deployed_bytes[offset + WORKLOAD_HEADER_SIZE:] != source_bytes[offset + WORKLOAD_HEADER_SIZE:]):
        raise RuntimeError("workload stamp changed bytes outside its declared header")
    if prepared == source_rom:
        shutil.copyfile(source_rom, pinned_rom)
    else:
        shutil.move(str(prepared), pinned_rom)
    deployed_digest = hashlib.sha256(deployed_bytes).hexdigest()
    require_rom_status(pinned_rom)
    source_rom.chmod(0o444)
    pinned_rom.chmod(0o444)
    validator = out / "validate-log"
    # Build before acquiring the console. This is a standalone stdlib Go file.
    with (out / "validator-build.log").open("wb") as build_log:
        subprocess.run(["go", "build", "-o", str(validator),
                        str(HERE / "runner/main.go")],
                       cwd=ROOT, stdout=build_log, stderr=subprocess.STDOUT,
                       check=True, timeout=60)

    record = {
        "schema": "tensor64-rsp-imem-paging-session-v1",
        "evidence": "MEASURED-PHYS; UNREVIEWED",
        "rom_sha256": deployed_digest,
        "source_sha256": digest,
        "deployed_sha256": deployed_digest,
        "source_rom": str(rom),
        "pinned_source_rom": str(source_rom),
        "pinned_rom": str(pinned_rom),
        "stamp_header_offset": offset if offset >= 0 else None,
        "stamp_header_bytes": WORKLOAD_HEADER_SIZE if offset >= 0 else 0,
        "stamp_only_difference_verified": True,
        "rom_readback_verified": False,
        "validator_sha256": hashlib.sha256(validator.read_bytes()).hexdigest(),
        "capture_seconds": args.seconds,
        "wait_lock_seconds": args.wait_lock,
        "passed": False,
        "park_verified": False,
    }
    try:
        with sc64_session("rsp-imem-paging", wait_timeout=args.wait_lock,
                          hold_timeout=args.seconds + 120, preflight_ping=True,
                          teardown_reboot=True, park_readback_path=out / "park.sram",
                          fail_closed_teardown=True) as session:
            session.record_rom(pinned_rom)
            require_session(session)
            port = _park_backend(session.port)
            record["port"] = port
            record["session_device"] = session.port
            require_rom_status(pinned_rom)
            if hashlib.sha256(pinned_rom.read_bytes()).hexdigest() != deployed_digest:
                raise RuntimeError("deployed ROM changed before upload")
            # repo_run retains the shared checkout guard; require_session and
            # require_rom_status above retain ownership and status checks.
            # deployer_cmd would silently generate another timestamped copy.
            upload_command = [str(live.DEPLOYER), "-p", port, "upload", "--reboot",
                              "--save-type", "sram", "--no-shadow", str(pinned_rom)]
            record["upload_command"] = upload_command
            upload = live.repo_run(upload_command, check=False, timeout=45)
            (out / "upload.log").write_text(upload.stdout + upload.stderr)
            if upload.returncode:
                raise RuntimeError(f"upload failed with status {upload.returncode}")
            record_uploaded_rom(pinned_rom)
            child = None
            capture_error = None
            try:
                with (out / "raw.log").open("xb") as log:
                    log.write(f"PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED\nROM_SHA256={deployed_digest}\n".encode("ascii"))
                    log.flush()
                    child = live.debug_process_bytes(port)
                    capture(child, log, args.seconds)
            except Exception as exc:
                capture_error = exc
            finally:
                live.terminate_child(child)
            validation = subprocess.run(
                [str(validator), "--rom", str(pinned_rom), "--log", str(out / "raw.log"),
                 "--out", str(out / "validation")],
                cwd=ROOT, text=True, capture_output=True, timeout=30)
            (out / "validation.log").write_text(validation.stdout + validation.stderr)
            if capture_error is not None:
                raise capture_error
            if validation.returncode:
                raise RuntimeError("Go log validation failed; see validation/receipt.json")
            session.record_result("OK")
        # Returning from fail-closed teardown establishes successful park readback.
        record["park_verified"] = True
        record["park_readback"] = str(out / "park.sram")
        record["passed"] = True
        record["pin"] = live.pin_record()
    except BaseException as exc:
        record["error"] = str(exc)
        raise
    finally:
        (out / "session.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"PASS PHYSICAL-CAPTURE-UNREVIEWED parked=1 receipt={out / 'session.json'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, default=DEFAULT_ROM)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=90)
    parser.add_argument("--wait-lock", type=float, default=0)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        print(f"rsp-imem-paging: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

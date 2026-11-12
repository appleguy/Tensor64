#!/usr/bin/env python3
"""Opt-in generic/paged captures under one existing SC64 session.

The default is a read-only dry run. --execute pins and stamps both exact ROMs,
captures each once, validates them jointly with the Go runner, and requires
verified parking before reporting success. No SC64 protocol is implemented here.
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

def capture(proc, log, seconds: float) -> None:
    """Preserve exact bytes from our child and stop at any terminal G3 record."""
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
                   (b"RSP CRASH", b"T64BENCH,CRASH", b"T64G3,FAIL", b"T64G3,ERROR")):
                raise RuntimeError("guest crash/failure marker")
            if b"T64G3,DONE," in line:
                # Successful DONE fields/counts and trailing records are checked
                # by the Go validator, including an explicit ok=0 terminal.
                done = True
        if len(pending) > 1024 * 1024:
            raise RuntimeError("unterminated guest line exceeds limit")
        if done:
            return


def pin_variant(rom, out, digest, patch, require_status, magic, header_size):
    out.mkdir(exist_ok=False)
    source, deployed = out / "source.z64", out / "deployed.z64"
    shutil.copyfile(rom, source)
    before = source.read_bytes()
    if hashlib.sha256(before).hexdigest() != digest:
        raise RuntimeError("source ROM changed while pinning")
    prepared = patch(source, rom_name=rom.stem, sha8=digest[:8])
    after = prepared.read_bytes()
    offset = before.find(magic)
    if offset < 0:
        if after != before:
            raise RuntimeError("ROM changed without a workload header")
    elif (offset + header_size > len(before) or len(after) != len(before)
          or before[:offset] != after[:offset]
          or before[offset + header_size:] != after[offset + header_size:]):
        raise RuntimeError("workload stamp changed bytes outside its header")
    if prepared == source:
        shutil.copyfile(source, deployed)
    else:
        shutil.move(str(prepared), deployed)
    require_status(deployed)
    source.chmod(0o444)
    deployed.chmod(0o444)
    return {
        "source_rom": str(rom),
        "pinned_source_rom": str(source),
        "deployed_rom": str(deployed),
        "source_sha256": digest,
        "deployed_sha256": hashlib.sha256(after).hexdigest(),
        "stamp_header_offset": offset if offset >= 0 else None,
        "stamp_header_bytes": header_size if offset >= 0 else 0,
        "stamp_only_difference_verified": True,
        "rom_readback_verified": False,
        "capture_complete": False,
        "raw_log": str(out / "raw.log"),
    }


def run(args):
    out = args.out.resolve()
    roms = {"generic": args.baseline.resolve(), "paged": args.paged.resolve()}
    if ROOT == out or ROOT in out.parents:
        raise ValueError("--out must be outside the checkout")
    if out.exists():
        raise ValueError("--out already exists; never overwrite a capture")
    if roms["generic"] == roms["paged"]:
        raise ValueError("baseline and paged ROM paths must differ")
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= 180:
        raise ValueError("--seconds must be in (0,180] per ROM")
    if not math.isfinite(args.wait_lock) or not 0 <= args.wait_lock <= 300:
        raise ValueError("--wait-lock must be in [0,300]")
    hashes = {}
    for variant, rom in roms.items():
        if not rom.is_file() or rom.stat().st_size < 65536:
            raise ValueError(f"missing or suspiciously short {variant} ROM")
        hashes[variant] = hashlib.sha256(rom.read_bytes()).hexdigest()
    if not args.execute:
        print("DRY_RUN_ONLY=1; NO_SC64_ACCESS")
        for variant, rom in roms.items():
            print(f"{variant.upper()}_ROM={rom} SOURCE_SHA256={hashes[variant]}")
        print(f"OUT={out} CAPTURE_SECONDS_PER_ROM={args.seconds} WAIT_LOCK_SECONDS={args.wait_lock}")
        print("With --execute: one session, two preserved workload-stamped ROMs, joint validation, verified park.")
        return

    # Hardware modules are not imported by a dry run.
    sys.path.insert(0, str(ROOT / "scripts"))
    import sc64_live as live
    from sc64_lock import (_park_backend, patch_workload_rom, record_uploaded_rom,
                           require_rom_status, sc64_session)
    from rom_readback_verify_v1 import require_session
    from t64_park_header import WORKLOAD_HEADER_MAGIC, WORKLOAD_HEADER_SIZE

    live.guard()
    for rom in roms.values():
        require_rom_status(rom)
    out.mkdir(parents=True, exist_ok=False)
    record = {
        "schema": "tensor64-rsp-g3-paging-session-v1",
        "evidence": "MEASURED-PHYS; UNREVIEWED",
        "capture_seconds_per_rom": args.seconds,
        "wait_lock_seconds": args.wait_lock,
        "passed": False,
        "park_verified": False,
        "rom_readback_verified": False,
        "variants": {},
    }
    try:
        for variant, rom in roms.items():
            record["variants"][variant] = pin_variant(
                rom, out / variant, hashes[variant], patch_workload_rom,
                require_rom_status, WORKLOAD_HEADER_MAGIC, WORKLOAD_HEADER_SIZE)
        validator = out / "validate-pair"
        # Compile before taking the console lock.
        with (out / "validator-build.log").open("xb") as build_log:
            subprocess.run(["go", "build", "-o", str(validator),
                            str(HERE / "runner/main.go")],
                           cwd=ROOT, stdout=build_log, stderr=subprocess.STDOUT,
                           check=True, timeout=60)
        record["validator_sha256"] = hashlib.sha256(validator.read_bytes()).hexdigest()
        failure = None
        with sc64_session("rsp-g3-paging-ab", wait_timeout=args.wait_lock,
                          hold_timeout=2 * args.seconds + 240, preflight_ping=True,
                          teardown_reboot=True, park_readback_path=out / "park.sram",
                          fail_closed_teardown=True) as session:
            require_session(session)
            port = _park_backend(session.port)
            record["port"], record["session_device"] = port, session.port
            try:
                for variant in ("generic", "paged"):
                    item = record["variants"][variant]
                    deployed = Path(item["deployed_rom"])
                    session.record_rom(deployed)
                    require_session(session)
                    require_rom_status(deployed)
                    if hashlib.sha256(deployed.read_bytes()).hexdigest() != item["deployed_sha256"]:
                        raise RuntimeError("deployed ROM changed before upload")
                    # Keep shared guards while avoiding deployer_cmd's second,
                    # hidden workload stamp and its deleted temporary ROM.
                    command = [str(live.DEPLOYER), "-p", port, "upload", "--reboot",
                               "--save-type", "sram", "--no-shadow", str(deployed)]
                    item["upload_command"] = command
                    upload = live.repo_run(command, check=False, timeout=45)
                    (out / variant / "upload.log").write_text(upload.stdout + upload.stderr)
                    if upload.returncode:
                        raise RuntimeError(f"{variant} upload failed with status {upload.returncode}")
                    record_uploaded_rom(deployed)
                    child = None
                    try:
                        with Path(item["raw_log"]).open("xb") as log:
                            log.write(("PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED\n"
                                       f"ROM_SHA256={item['deployed_sha256']}\n").encode("ascii"))
                            log.flush()
                            child = live.debug_process_bytes(port)
                            capture(child, log, args.seconds)
                        item["capture_complete"] = True
                    finally:
                        live.terminate_child(child)
                    if hashlib.sha256(deployed.read_bytes()).hexdigest() != item["deployed_sha256"]:
                        raise RuntimeError("deployed ROM changed during capture")
                generic, paged = record["variants"]["generic"], record["variants"]["paged"]
                command = [str(validator), "--baseline", generic["deployed_rom"],
                           "--paged", paged["deployed_rom"],
                           "--baseline-log", generic["raw_log"],
                           "--paged-log", paged["raw_log"],
                           "--out", str(out / "validation")]
                record["validation_command"] = command
                validation = subprocess.run(command, cwd=ROOT, text=True,
                                            capture_output=True, timeout=30)
                (out / "validation.log").write_text(validation.stdout + validation.stderr)
                if validation.returncode:
                    raise RuntimeError("Go joint validation failed; see validation/receipt.json")
                session.record_result("OK")
            except BaseException as exc:
                # Let normal session exit complete the fail-closed park before
                # propagating a capture/validation failure.
                session.record_result("FAIL")
                failure = exc
        record["park_verified"] = True
        record["park_readback"] = str(out / "park.sram")
        if failure is not None:
            raise failure
        record["passed"] = True
        record["pin"] = live.pin_record()
    except BaseException as exc:
        record["error"] = str(exc)
        raise
    finally:
        (out / "session.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"PASS PHYSICAL-CAPTURE-UNREVIEWED parked=1 receipt={out / 'session.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--paged", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--wait-lock", type=float, default=0)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        print(f"rsp-g3-paging: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

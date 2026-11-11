#!/usr/bin/env python3
"""Single-session upload, telemetry capture and strict verification for held-out X5."""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import sc64_live as live
from sc64_lock import sc64_session, require_rom_status
from run_e2e_decoder_v1_physical import GuestCrash, Tee, wait_for_guest_save
from experiments.t64_quality.verify_heldout_x5_pingpong_capture_v2 import verify


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_build(build: Path) -> dict:
    meta = json.loads((build / "manifest.json").read_text())
    if meta.get("schema") != "tensor64-heldout-x5-pingpong-build-v2":
        raise ValueError("unsupported X5 held-out build schema")
    for name, key in (("heldout_x5_pingpong_v2.z64", "rom_sha256"),
                      ("heldout_x5_pingpong_v2.elf", "elf_sha256"),
                      ("expected.json", "expected_sha256")):
        if sha(build / name) != meta.get(key):
            raise ValueError(f"build digest mismatch: {name}")
    rom = (build / "heldout_x5_pingpong_v2.z64").read_bytes()
    if len(rom) != meta.get("rom_bytes") or rom[:4] != bytes.fromhex("801f0705") or rom[0x3B:0x3E] != b"NZL":
        raise ValueError("ROM header/size mismatch")
    if meta.get("rom_build_id", "").encode() not in rom:
        raise ValueError("ROM build identity missing")
    if meta.get("physical_upload_performed") is not False or meta.get("physical_measurement_taken") is not False:
        raise ValueError("builder manifest contains physical claims")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--wait-lock", type=float, default=300.0)
    ap.add_argument("--session-limit", type=float, default=1200.0)
    args = ap.parse_args()
    live.guard()
    if args.session_limit <= 0 or args.session_limit > 1200:
        raise ValueError("session limit must be in (0, 1200] seconds")
    build, out = args.build.expanduser().resolve(), args.output.expanduser()
    meta = validate_build(build)
    require_rom_status(build / "heldout_x5_pingpong_v2.z64")
    if out.exists():
        raise ValueError("physical evidence output is create-only")
    out.mkdir(parents=True, exist_ok=False)
    for name in ("manifest.json", "heldout_x5_pingpong_v2.z64", "heldout_x5_pingpong_v2.elf", "expected.json",
                 "heldout_x5_pingpong_plan_v1.json", "source_prompts.json"):
        p = build / name
        if p.exists(): shutil.copyfile(p, out / name)
    receipt: dict = {"schema": "heldout-x5-pingpong-run-v2", "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                     "rom_sha256": meta["rom_sha256"], "physical_upload_performed": False,
                     "physical_measurement_taken": False, "status": "starting", "staged_mode": False,
                     "session_limit_seconds": args.session_limit, "repetitions_per_case": meta.get("repetitions_per_case"), "capture": "pending"}
    (out / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    proc = None
    start = time.monotonic()

    def save_receipt() -> None:
        receipt["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        (out / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

    with sc64_session("held-out X5 ping-pong SOL5 v2; <=20min; one ROM; no staged continuation",
                      wait_timeout=args.wait_lock, hold_timeout=args.session_limit,
                      preflight_ping=True, teardown_reboot=True):
        try:
            port = live.choose_port()
            receipt["port"] = port; save_receipt()
            rom = build / "heldout_x5_pingpong_v2.z64"
            # Keep stdin=PIPE: sc64deployer waits for its input pipe to close before the guest starts.
            cp = subprocess.run([str(live.DEPLOYER), "-p", port, "upload", "--reboot", "--save-type", "sram",
                                 "--no-shadow", str(rom)], stdin=subprocess.PIPE, text=True,
                                capture_output=True, check=False, timeout=120)
            (out / "upload.log").write_text(cp.stdout + cp.stderr)
            live.print_cp(cp)
            if cp.returncode:
                raise RuntimeError(f"sc64deployer upload failed ({cp.returncode})")
            receipt["physical_upload_performed"] = True; receipt["status"] = "uploaded"; save_receipt()
            proc = live.debug_process(port)
            budget = min(1120.0, args.session_limit - (time.monotonic() - start) - 30.0)
            if budget <= 0: raise TimeoutError("no capture budget remains inside session limit")
            fatal: list[str] = []
            partial = [""]

            def emit(chunk, **kwargs):
                print(chunk, **kwargs)
                partial[0] += chunk
                *lines, partial[0] = partial[0].split("\n")
                for line in lines:
                    line = line.strip()
                    if fatal:
                        continue
                    if line.startswith("ERROR,") or "STATUS,heldout_x5_pingpong,failed" in line:
                        fatal.append(f"guest error/failure telemetry before completion: {line}")
                        raise RuntimeError(fatal[0])
                    if "CRASH" in line:
                        fatal.append(line)
                        raise GuestCrash(line)

            try:
                with (out / "guest_usb.log").open("w") as log:
                    terminal, cancelled = wait_for_guest_save(proc, budget, None, log, emit=emit)
            except GuestCrash as exc:
                receipt.update(status="guest_crash", guest_crash=str(exc)); save_receipt(); raise
            live.terminate_child(proc); proc = None
            if cancelled or terminal is None:
                raise TimeoutError("guest did not emit complete DONE save marker")
            receipt["terminal_usb_line"] = terminal; receipt["passive_completion_observed"] = True; save_receipt()
            with (out / "capture.log").open("w") as log:
                with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
                    rc = live.capture(port, out / "capture", build / "heldout_x5_pingpong_v2.elf")
            if rc:
                raise RuntimeError("SC64 telemetry capture failed")
            report = verify(build, out / "capture/telemetry.sav")
            (out / "strict.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
            receipt.update(status=report["status"], physical_measurement_taken=True,
                           sram_sha256=sha(out / "capture/telemetry.sav"), strict_report="strict.json")
            save_receipt()
            print(json.dumps({"status": report["status"], "rom_sha256": meta["rom_sha256"],
                              "cases": list(report["cases"]), "evidence": str(out)}, indent=2), flush=True)
        except BaseException as exc:
            receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            save_receipt()
            raise
        finally:
            live.terminate_child(proc)
            receipt["completed_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
            receipt["locked_session_seconds"] = time.monotonic() - start
            save_receipt()


if __name__ == "__main__":
    main()

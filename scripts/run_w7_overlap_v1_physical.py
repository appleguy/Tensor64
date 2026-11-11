#!/usr/bin/env python3
"""Upload and capture one W7 ROM on a physical SC64 session. Build/host workflows must not call this script."""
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
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import sc64_live as live
from sc64_lock import sc64_session, require_rom_status
from run_e2e_decoder_v1_physical import GuestCrash, Tee, wait_for_guest_save
from experiments.t64_quality.verify_w7_overlap_v1 import (
    case_summary, validate_capture, p4_summary, records,
)
from scripts.verify_grouped_stream_physical import read_crc_checked_payload


def apply_guest_errors(ok: bool, errors: list[str], guest_errors: list[str]) -> tuple[bool, list[str]]:
    merged = list(errors)
    for line in guest_errors:
        if line not in merged:
            merged.append(line)
    return ok and not guest_errors, merged


def write_capture_failure_artifacts(out: Path, errors: list[str]) -> None:
    """Leave reviewable failure artifacts even when the bounded SRAM read or CRC decode fails."""
    (out / "telemetry.txt").write_text("")
    strict = {"schema": "tensor64-w7-overlap-capture-v1", "passed": False,
              "errors": list(errors), "case_summary": {}}
    if (out / "manifest.json").exists():
        try:
            manifest = json.loads((out / "manifest.json").read_text())
            if manifest.get("rom") == "b": strict["p4"] = {}
        except (OSError, ValueError):
            pass
    (out / "strict.json").write_text(json.dumps(strict, indent=2, sort_keys=True) + "\n")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_build(build: Path, rom: str) -> dict:
    meta = json.loads((build / "manifest.json").read_text())
    if meta.get("schema") != "tensor64-w7-overlap-build-v1" or meta.get("rom") != rom:
        raise ValueError("W7 build manifest schema/ROM mismatch")
    rom_path = build / meta["rom_file"]
    elf_path = build / meta["elf_file"]
    if sha(rom_path) != meta.get("rom_sha256") or sha(elf_path) != meta.get("elf_sha256"):
        raise ValueError("ROM or ELF digest differs from its build manifest")
    image = rom_path.read_bytes()
    if len(image) != meta.get("rom_bytes") or image[:4] != bytes.fromhex("801f0705") or image[0x3B:0x3E] != b"NZL":
        raise ValueError("ROM header/size mismatch")
    if meta.get("rom_build_id", "").encode() not in image:
        raise ValueError("ROM build identity is missing")
    if meta.get("physical_upload_performed") is not False or meta.get("physical_measurement_taken") is not False:
        raise ValueError("build manifest contains physical claims")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rom", choices=("a", "b"), required=True)
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--wait-lock", type=float, default=300.0)
    ap.add_argument("--session-limit", type=float, default=900.0)
    a = ap.parse_args()
    live.guard()
    if a.session_limit <= 0 or a.session_limit > 900:
        raise ValueError("session limit must be in (0, 900] seconds")
    build, out = a.build.expanduser().resolve(), a.output.expanduser()
    meta = validate_build(build, a.rom)
    require_rom_status(build / meta["rom_file"])
    if out.exists():
        raise ValueError("physical evidence output is create-only")
    out.mkdir(parents=True, exist_ok=False)
    rom_path, elf_path = build / meta["rom_file"], build / meta["elf_file"]
    shutil.copyfile(build / "manifest.json", out / "manifest.json")
    shutil.copyfile(rom_path, out / rom_path.name)
    shutil.copyfile(elf_path, out / elf_path.name)
    receipt = {"schema": "tensor64-w7-overlap-run-v1", "rom": a.rom,
               "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
               "rom_sha256": meta["rom_sha256"], "physical_upload_performed": False,
               "physical_measurement_taken": False, "status": "starting",
               "session_limit_seconds": a.session_limit, "capture": "pending"}
    (out / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    proc = None; start = time.monotonic()

    def save_receipt() -> None:
        receipt["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        (out / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

    with sc64_session(f"W7 overlap ROM {a.rom.upper()} build {meta['rom_build_id']}; <=15min",
                      wait_timeout=a.wait_lock, hold_timeout=a.session_limit,
                      preflight_ping=True, teardown_reboot=True):
        try:
            port = live.choose_port(); receipt["port"] = port; save_receipt()
            cp = subprocess.run([str(live.DEPLOYER), "-p", port, "upload", "--reboot", "--save-type", "sram",
                                 "--no-shadow", str(rom_path)], stdin=subprocess.PIPE, text=True,
                                capture_output=True, check=False, timeout=120)
            (out / "upload.log").write_text(cp.stdout + cp.stderr); live.print_cp(cp)
            if cp.returncode:
                raise RuntimeError(f"sc64deployer upload failed ({cp.returncode})")
            receipt["physical_upload_performed"] = True; receipt["status"] = "uploaded"; save_receipt()
            proc = live.debug_process(port)
            budget = min(780.0, a.session_limit - (time.monotonic() - start) - 30.0)
            if budget <= 0:
                raise TimeoutError("no capture budget remains inside session limit")
            fatal: list[str] = []; partial = [""]

            def emit(chunk, **kwargs):
                print(chunk, **kwargs)
                partial[0] += chunk
                *lines, partial[0] = partial[0].split("\n")
                for line in lines:
                    line = line.strip()
                    if line.startswith("ERROR,") or f"STATUS,w7_overlap_{a.rom},failed" in line:
                        if line not in fatal: fatal.append(line)
                    if "CRASH" in line:
                        fatal.append(line)
                        raise GuestCrash(line)

            try:
                with (out / "guest_usb.log").open("w") as log:
                    terminal, cancelled = wait_for_guest_save(proc, budget, None, log, emit=emit)
            except GuestCrash as exc:
                receipt.update(status="guest_crash", guest_crash=str(exc)); save_receipt(); raise
            live.terminate_child(proc); proc = None
            if (cancelled or terminal is None) and not fatal:
                raise TimeoutError("guest did not emit a complete telemetry save marker")
            receipt["terminal_usb_line"] = terminal
            receipt["passive_completion_observed"] = terminal is not None
            if fatal: receipt["guest_errors"] = list(fatal)
            save_receipt()
            try:
                with (out / "capture.log").open("w") as log:
                    with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
                        rc = live.capture(port, out / "capture", elf_path)
                if rc:
                    raise RuntimeError(f"SC64 telemetry capture failed (exit {rc})")
                telemetry_text, sram_meta = read_crc_checked_payload((out / "capture/telemetry.sav").read_bytes())
            except Exception as exc:
                errors = [*fatal, f"{type(exc).__name__}: {exc}"]
                write_capture_failure_artifacts(out, errors)
                raise RuntimeError("guest error telemetry retained; SRAM capture failed: " + "; ".join(errors)) from exc
            (out / "telemetry.txt").write_text(telemetry_text)
            ok, errors = validate_capture(meta, telemetry_text)
            ok, errors = apply_guest_errors(ok, errors, fatal)
            strict = {"schema": "tensor64-w7-overlap-capture-v1", "passed": ok, "errors": errors,
                      "sram_meta": sram_meta,
                      "case_summary": case_summary(telemetry_text, a.rom) if ok else {}}
            if a.rom == "b": strict["p4"] = p4_summary(records(telemetry_text, "T64BENCH,W7_P4_WIN,"))
            (out / "strict.json").write_text(json.dumps(strict, indent=2, sort_keys=True) + "\n")
            if not ok:
                raise RuntimeError("W7 capture failed: " + "; ".join(errors))
            receipt.update(status="completed", physical_measurement_taken=True,
                           telemetry_sha256=sha(out / "capture/telemetry.sav"), strict_report="strict.json")
            save_receipt()
            print(json.dumps({"status": receipt["status"], "rom": a.rom, "rom_sha256": meta["rom_sha256"],
                              "evidence": str(out)}, indent=2), flush=True)
        except BaseException as exc:
            receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}"); save_receipt(); raise
        finally:
            if proc:
                live.terminate_child(proc)


if __name__ == "__main__":
    main()

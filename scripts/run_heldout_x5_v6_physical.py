#!/usr/bin/env python3
"""Upload and capture one held-out X5 v6 ROM on a physical SC64 session. Build/host workflows must not call this script.

The operator (t64-codesign) runs this under the SC64 lock after freezing predictions."""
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
from t64_screens import collect_screens, write_screens
from run_e2e_decoder_v1_physical import GuestCrash, Tee, wait_for_guest_save
from experiments.t64_quality.verify_heldout_x5_v6 import load_prompt_ids, validate_capture
from scripts.verify_grouped_stream_physical import read_crc_checked_payload


def apply_guest_errors(ok: bool, errors: list[str], guest_errors: list[str]) -> tuple[bool, list[str]]:
    """X5 v6 has no stub cases: every guest ERROR/CRASH line fails the capture."""
    real = list(guest_errors)
    merged = list(errors)
    for line in real:
        if line not in merged:
            merged.append(line)
    return ok and not real, merged


def write_capture_failure_artifacts(out: Path, errors: list[str]) -> None:
    """Leave reviewable failure artifacts even when the bounded SRAM read or CRC decode fails."""
    (out / "telemetry.txt").write_text("")
    strict = {"schema": "tensor64-x5v6-capture-v1", "passed": False, "errors": list(errors), "cases": {}}
    (out / "strict.json").write_text(json.dumps(strict, indent=2, sort_keys=True) + "\n")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def host_bracket_inputs(rom: Path, manifest: Path) -> dict:
    """Snapshot inputs outside the measured interval; this is not a certificate."""
    paths = {"rom": rom, "manifest": manifest, "runner": Path(__file__).resolve(),
             "deployer": Path(live.DEPLOYER).resolve(),
             "terminal_reader": Path(sys.modules[wait_for_guest_save.__module__].__file__).resolve()}
    return {name: {"path": str(path), "sha256": sha(path)} for name, path in paths.items()}


def save_host_bracket(out: Path, before: dict, after: dict, start_ns: int,
                      end_ns: int, terminal: str, port: str) -> None:
    """Save raw host observations only; independent evidence remains mandatory."""
    clock = time.get_clock_info("monotonic")
    artifact = {"schema": "tensor64-x5v6-host-bracket-observation-v2",
                "scope": "before_decoder_upload_to_after_terminal_reader",
                "run_directory": str(out.resolve()), "port": port,
                "clock": {"implementation": clock.implementation,
                          "resolution_seconds": clock.resolution,
                          "monotonic": clock.monotonic, "adjustable": clock.adjustable},
                "start_ns": start_ns, "end_ns": end_ns,
                "duration_ns": end_ns - start_ns, "terminal": terminal,
                "inputs_before": before, "inputs_after": after,
                "input_snapshots_match": before == after,
                "guest_usb_sha256": sha(out / "guest_usb.log"),
                "qualified_bound": False, "chronology_verified": False,
                "limitations": ["matching snapshots do not prove input stability during the interval",
                                "host clock uncertainty and suspend continuity unverified",
                                "frequency ceiling and hardware identity not established",
                                "capture binding, guest resets and cross-writer ordering unverified"]}
    (out / "host_bracket_observation.json").write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")


def validate_build(build: Path) -> dict:
    meta = json.loads((build / "manifest.json").read_text())
    if meta.get("schema") != "tensor64-x5v6-build-v1":
        raise ValueError("X5 v6 build manifest schema mismatch")
    if not all(k in meta for k in ("build", "groups", "loops_per_group")):
        raise ValueError("X5 v6 build manifest lacks build/groups/loops_per_group")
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
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--wait-lock", type=float, default=300.0)
    ap.add_argument("--session-limit", type=float, default=900.0)
    ap.add_argument("--record-host-bracket", action="store_true",
                    help="record provisional host timing around upload through terminal; does not certify chronology")
    a = ap.parse_args()
    live.guard()
    if a.session_limit <= 0 or a.session_limit > 900:
        raise ValueError("session limit must be in (0, 900] seconds")
    build, out = a.build.expanduser().resolve(), a.output.expanduser()
    meta = validate_build(build)
    require_rom_status(build / meta["rom_file"])
    if out.exists():
        raise ValueError("physical evidence output is create-only")
    out.mkdir(parents=True, exist_ok=False)
    rom_path, elf_path = build / meta["rom_file"], build / meta["elf_file"]
    shutil.copyfile(build / "manifest.json", out / "manifest.json")
    shutil.copyfile(rom_path, out / rom_path.name)
    shutil.copyfile(elf_path, out / elf_path.name)
    receipt = {"schema": "tensor64-x5v6-run-v1", "ffn": meta["ffn"], "build": meta["build"], "groups": meta["groups"],
               "loops_per_group": meta["loops_per_group"],
               "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
               "rom_sha256": meta["rom_sha256"], "physical_upload_performed": False,
               "physical_measurement_taken": False, "status": "starting",
               "session_limit_seconds": a.session_limit, "capture": "pending"}
    (out / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    proc = None; start = time.monotonic()

    def save_receipt() -> None:
        receipt["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        (out / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

    with sc64_session(f"X5 v6 {meta['build']} F{meta['ffn']} build {meta['rom_build_id']}; <=15min",
                      wait_timeout=a.wait_lock, hold_timeout=a.session_limit,
                      preflight_ping=True, teardown_reboot=True) as session:
        try:
            port = live.choose_port(); receipt["port"] = port; save_receipt()
            bracket_before = host_bracket_inputs(rom_path, build / "manifest.json") if a.record_host_bracket else None
            bracket_start_ns = time.monotonic_ns() if a.record_host_bracket else None
            cp = subprocess.run([str(live.DEPLOYER), "-p", port, "upload", "--reboot", "--save-type", "sram",
                                 "--no-shadow", str(rom_path)], stdin=subprocess.PIPE, text=True,
                                capture_output=True, check=False, timeout=120)
            (out / "upload.log").write_text(cp.stdout + cp.stderr); live.print_cp(cp)
            if cp.returncode:
                raise RuntimeError(f"sc64deployer upload failed ({cp.returncode})")
            session.record_rom(rom_path)
            receipt["physical_upload_performed"] = True; receipt["status"] = "uploaded"; save_receipt()
            proc = live.debug_process(port, cwd=out.resolve())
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
                    if line.startswith("ERROR,") or "STATUS,heldout_x5_v6,failed" in line:
                        if line not in fatal: fatal.append(line)
                    if "CRASH" in line:
                        fatal.append(line)
                        raise GuestCrash(line)

            try:
                with (out / "guest_usb.log").open("w") as log:
                    terminal, cancelled = wait_for_guest_save(proc, budget, None, log, emit=emit)
                    bracket_end_ns = time.monotonic_ns() if a.record_host_bracket else None
            except GuestCrash as exc:
                session.record_result("CRASH")
                receipt.update(status="guest_crash", guest_crash=str(exc)); save_receipt(); raise
            live.terminate_child(proc); proc = None
            if (cancelled or terminal is None) and not fatal:
                raise TimeoutError("guest did not emit a complete telemetry save marker")
            if a.record_host_bracket and not cancelled and terminal is not None and not fatal:
                bracket_after = host_bracket_inputs(rom_path, build / "manifest.json")
                save_host_bracket(out, bracket_before, bracket_after, bracket_start_ns,
                                  bracket_end_ns, terminal, port)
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
            usb_text = (out / "guest_usb.log").read_text(errors="replace")
            proj = (build / "engram_proj.bin").read_bytes() if (build / "engram_proj.bin").exists() else None
            ok, errors, extras = validate_capture(meta, telemetry_text, usb_text, proj, load_prompt_ids(build), out, build)
            ok, errors = apply_guest_errors(ok, errors, fatal)
            pin = live.pin_record()
            (out / "pin.json").write_text(json.dumps(pin, indent=2, sort_keys=True) + "\n")
            if not pin["all_modules_match"]:  # a module imported after the pin differs from the pinned commit
                ok = False
                errors = [*errors, "pin drift: " + ",".join(k for k, v in pin["modules"].items() if not v["matches_pinned_commit"])]
            strict = {"schema": "tensor64-x5v6-capture-v1", "passed": ok, "errors": errors, "sram_meta": sram_meta,
                      "pin": {"commit": pin["commit"], "all_modules_match": pin["all_modules_match"]}, **extras}
            (out / "strict.json").write_text(json.dumps(strict, indent=2, sort_keys=True) + "\n")
            if not ok:
                raise RuntimeError("X5 v6 capture failed: " + "; ".join(errors))
            receipt.update(status="completed", physical_measurement_taken=True,
                           telemetry_sha256=sha(out / "capture/telemetry.sav"), strict_report="strict.json")
            save_receipt()
            session.record_result("OK")
            print(json.dumps({"status": receipt["status"], "build": meta["build"], "ffn": meta["ffn"], "rom_sha256": meta["rom_sha256"],
                              "evidence": str(out)}, indent=2), flush=True)
        except BaseException as exc:
            receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}"); save_receipt(); raise
        finally:
            if proc:
                live.terminate_child(proc)
            log_path = out / 'guest_usb.log'
            if log_path.is_file():
                screens = collect_screens(out, log_path.read_text(errors='replace'))
                write_screens(out, screens)
                receipt['screenshots'] = screens
                save_receipt()


if __name__ == "__main__":
    main()

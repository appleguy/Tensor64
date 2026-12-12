#!/usr/bin/env python3
"""One guarded stock-settings RDRAM console-suite run.

Uploads the suite ROM through the exclusive SC64 session, captures the raw
USB debug bytes behind a pre-listener UUID marker, reads the uploaded ROM
back, restores a known-good demo ROM, then runs the strict verifier.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import sc64_hold  # noqa: E402
from sc64_lock import sc64_session  # noqa: E402

DEPLOYER = ROOT / "dist/summercart64_payload/host-tools/sc64deployer"
PROBE = ROOT / "benchmarks/n64/rdram_console_suite"
sys.path.insert(0, str(PROBE))
import pi_profile  # noqa: E402

DONE_PREFIX = "T64RDSUITE,DONE"
ERROR_PREFIX = "T64RDSUITE,ERROR"
MARKER = b"T64RUNNER,SESSION,id="
SESSION_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
DEFAULT_PARK = Path.home() / "T64-build/scan32-v4/w5gptq/pebble25_demo.z64"
DEFAULT_HOLD = Path.home() / "T64-build/scan32-v4/state/cdb3-hold.json"


def zhash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def canonical_json_sha(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def run_deployer(port: str | None, args: list[str], *, timeout: float) -> subprocess.CompletedProcess:
    cmd = [str(DEPLOYER)] + (["-p", port] if port else []) + args
    return subprocess.run(cmd, text=True, stdin=subprocess.PIPE, capture_output=True,
                          timeout=timeout, check=False)


def discover_port() -> str:
    cp = run_deployer(None, ["list"], timeout=30)
    ports = re.findall(r"at port \[(ftdi://[^\]]+)\]", cp.stdout + cp.stderr)
    if not ports:
        ports = re.findall(r"at port \[(serial://[^\]]+)\]", cp.stdout + cp.stderr)
    if not ports:
        raise SystemExit("no SC64 port found in sc64deployer list output")
    return ports[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rom", type=Path, required=True)
    ap.add_argument("--build-receipt", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--restore-rom", type=Path, default=DEFAULT_PARK)
    ap.add_argument("--port")
    ap.add_argument("--session-limit", type=float, default=900.0)
    ap.add_argument("--hold-path", type=Path,
                    default=Path(os.environ.get("T64_SC64_HOLD_PATH", str(DEFAULT_HOLD))))
    ap.add_argument("--console-identity", default="SC64A9NQ69")
    ap.add_argument("--installed-gateware", choices=[v[0] for v in pi_profile.PROFILES.values()],
                    help="installed device identity from the flash record, required for a live run")
    ap.add_argument("--offline-preflight", action="store_true")
    args = ap.parse_args()

    rom = args.rom.expanduser().resolve()
    receipt_path = args.build_receipt.expanduser().resolve()
    out = args.output.expanduser().resolve()
    restore = args.restore_rom.expanduser().resolve()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    try:
        profile = pi_profile.profile(receipt)
        if not args.offline_preflight or args.installed_gateware:
            pi_profile.deployment_profile(receipt, args.installed_gateware)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if zhash(PROBE / "pi_profile.py") != receipt.get("pi_policy_sha256"):
        raise SystemExit("PI profile source differs from the build receipt")
    if not rom.is_file() or zhash(rom) != receipt.get("rom_sha256"):
        raise SystemExit("ROM bytes differ from the build receipt")
    case_list_path = Path(receipt["case_list_path"])
    if not case_list_path.is_absolute():
        case_list_path = ROOT / case_list_path
    if not case_list_path.is_file() or canonical_json_sha(
            json.loads(case_list_path.read_text(encoding="utf-8"))) != receipt.get("case_list_sha256"):
        raise SystemExit("case list does not match the build receipt")
    asset_path = Path(receipt["case_list_path"]).parent / "suite_pi.bin"
    if not asset_path.is_file() or zhash(asset_path) != receipt.get("pi_asset_sha256"):
        raise SystemExit("PI asset does not match the build receipt")
    verifier = PROBE / "verify_capture.py"
    if not verifier.is_file() or zhash(verifier) != receipt.get("verifier_sha256"):
        raise SystemExit("suite verifier does not match the build receipt")
    if not DEPLOYER.is_file():
        raise SystemExit(f"SC64 deployer missing: {DEPLOYER}")
    if not restore.is_file():
        raise SystemExit(f"restore ROM missing: {restore}")

    os.environ["T64_SC64_HOLD_PATH"] = str(args.hold_path.expanduser())
    hold = sc64_hold.hold_state()
    if hold.get("active"):
        raise SystemExit(f"SC64 hold is active: {hold.get('reason')} ({hold.get('source')})")

    if args.offline_preflight:
        print(f"OFFLINE PREFLIGHT PASS: {rom} sha256={receipt['rom_sha256']}")
        print(f"build_id={receipt['build_id']} cases={receipt['case_count']} reps={receipt['repetitions']}")
        print(f"hold released: {hold.get('source')} reason={hold.get('reason')!r}")
        print("stopped before console session; no upload or physical run was attempted")
        return 0

    out.mkdir(parents=True, exist_ok=False)
    meta: dict = {
        "schema": "t64_rdram_console_suite_run_meta_v1",
        "evidence_class": "PHYS",
        "status": "starting",
        "started_utc": utc(),
        "host": os.uname().nodename,
        "rom": str(rom),
        "rom_sha256": receipt["rom_sha256"],
        "rom_bytes": rom.stat().st_size,
        "build_id": receipt["build_id"],
        "pi": receipt["pi"],
        "declared_gateware": args.installed_gateware,
        "build_receipt_path": str(receipt_path),
        "build_receipt_sha256": zhash(receipt_path),
        "case_list_path": str(case_list_path),
        "case_list_sha256": receipt["case_list_sha256"],
        "pi_asset_path": str(asset_path),
        "pi_asset_sha256": receipt["pi_asset_sha256"],
        "runner_path": "scripts/run_rdram_console_suite_physical.py",
        "runner_sha256": zhash(Path(__file__).resolve()),
        "verifier_path": str(verifier.relative_to(ROOT)),
        "verifier_sha256": zhash(verifier),
        "deployer_path": str(DEPLOYER),
        "deployer_sha256": zhash(DEPLOYER) if DEPLOYER.is_file() else None,
        "hold": {"path": str(args.hold_path.expanduser()),
                 "state": hold,
                 "sha256": zhash(args.hold_path.expanduser())
                 if args.hold_path.expanduser().is_file() else None},
        "console_id_expected": args.console_identity,
        "session_limit_seconds": args.session_limit,
        "restore_rom_path": str(restore),
        "restore_rom_sha256_expected": zhash(restore),
        "uploaded": False,
        "physical_run_performed": False,
    }

    def save() -> None:
        meta["updated_utc"] = utc()
        tmp = out / "run_meta.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(out / "run_meta.json")

    save()
    with sc64_session(f"RDRAM console suite stock arm; <={int(args.session_limit)}s",
                      wait_timeout=300.0, hold_timeout=args.session_limit + 120.0,
                      preflight_ping=True, teardown_reboot=False) as session:
        port = args.port or discover_port()
        meta["port"] = port
        identity = session.identify()
        meta["console_identity"] = identity or "unknown"
        meta["session_started_utc"] = utc()
        save()

        upload = run_deployer(port, ["upload", "--reboot", "--save-type", "sram",
                                     "--no-shadow", str(rom)], timeout=180)
        (out / "upload.log").write_text(upload.stdout + upload.stderr, encoding="utf-8")
        meta["upload"] = {"returncode": upload.returncode,
                          "status": "passed" if upload.returncode == 0 else "failed",
                          "log_sha256": zhash(out / "upload.log")}
        if upload.returncode:
            meta["status"] = "upload_failed"
            save()
            return 1
        session.record_rom(rom)
        meta["uploaded"] = True
        save()

        print(f"PHYSICAL_START profile={profile} rom_sha256={receipt['rom_sha256']} "
              f"identity={identity} upload_rc=0", flush=True)
        raw_path = out / "usb_raw.bin"
        session_id = str(uuid.uuid4())
        marker = MARKER + session_id.encode() + b"\n"
        with raw_path.open("xb") as raw_stream:
            raw_stream.write(marker)
            raw_stream.flush()
            os.fsync(raw_stream.fileno())
            meta.update(runner_session_id=session_id,
                        runner_session_marker_flushed=True,
                        runner_session_marker_created_at=utc(),
                        capture_path=raw_path.name)
            save()

            proc = subprocess.Popen(
                [str(DEPLOYER), "-p", port, "debug", "--no-writeback"],
                cwd=out, text=False, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, bufsize=0)
            q: "queue.Queue[bytes | None]" = queue.Queue()

            def reader() -> None:
                stream = proc.stdout
                if stream is None:
                    q.put(None)
                    return
                while True:
                    chunk = stream.read(65536)
                    if not chunk:
                        break
                    q.put(chunk)
                q.put(None)

            threading.Thread(target=reader, daemon=True).start()
            deadline = time.monotonic() + args.session_limit
            pending = bytearray()
            done_seen = False
            error_lines: list[str] = []
            line_count = 0
            guest_path = out / "usb_guest_raw.txt"
            log_path = out / "usb_log.txt"
            started = time.monotonic()

            def consume(data: bytes, guest_file, log_file) -> None:
                nonlocal line_count
                raw_stream.write(data)
                guest_file.write(data)
                pending.extend(data)
                while True:
                    newline = pending.find(b"\n")
                    if newline < 0:
                        break
                    raw_line = bytes(pending[:newline + 1])
                    del pending[:newline + 1]
                    text = raw_line.decode("utf-8", errors="replace")
                    log_file.write(f"{utc()} {text}")
                    log_file.flush()
                    line_count += 1
                    stripped = text.strip()
                    if stripped.startswith(DONE_PREFIX):
                        nonlocal done_seen
                        done_seen = True
                    if stripped.startswith(ERROR_PREFIX):
                        error_lines.append(stripped)

            with guest_path.open("xb") as guest_file, log_path.open("x", encoding="utf-8") as log_file:
                meta["listener_started_utc"] = utc()
                meta["capture_stream_started_at"] = utc()
                save()
                while time.monotonic() < deadline:
                    try:
                        chunk = q.get(timeout=1.0)
                    except queue.Empty:
                        if done_seen:
                            break
                        if proc.poll() is not None:
                            break
                        continue
                    if chunk is None:
                        break
                    consume(chunk, guest_file, log_file)
                    if done_seen:
                        break
                drain_until = time.monotonic() + 0.5
                while time.monotonic() < drain_until:
                    try:
                        chunk = q.get(timeout=0.1)
                    except queue.Empty:
                        break
                    if chunk is None:
                        break
                    consume(chunk, guest_file, log_file)

            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
            terminal = "DONE" if done_seen and not error_lines else (
                "GUEST_ERROR" if error_lines else "TIMEOUT")
            meta.update(terminal=terminal, guest_lines=line_count,
                        error_lines=error_lines,
                        terminal_observed_utc=utc(),
                        terminal_elapsed_s=round(time.monotonic() - started, 3))
            meta["physical_run_performed"] = done_seen
            save()

        raw_bytes = raw_path.read_bytes()
        header, separator, payload = raw_bytes.partition(b"\n")
        meta.update(raw_capture_path=raw_path.name,
                    capture_size_bytes=len(raw_bytes),
                    capture_sha256=hashlib.sha256(raw_bytes).hexdigest(),
                    capture_payload_size_bytes=len(payload),
                    capture_payload_sha256=hashlib.sha256(payload).hexdigest(),
                    uuid_marker_matches=bool(separator and header == marker[:-1]),
                    capture_closed_utc=utc())
        save()

        readback = out / "uploaded_rom_readback.z64"
        cp = run_deployer(port, ["dump", "0x00000000", hex(rom.stat().st_size), str(readback)],
                          timeout=180)
        (out / "readback.log").write_text(cp.stdout + cp.stderr, encoding="utf-8")
        readback_ok = cp.returncode == 0 and readback.is_file() and zhash(readback) == receipt["rom_sha256"]
        meta["upload_readback"] = {"returncode": cp.returncode,
                                   "status": "passed" if readback_ok else "failed",
                                   "path": readback.name,
                                   "sha256": zhash(readback) if readback.is_file() else None,
                                   "bytes": readback.stat().st_size if readback.is_file() else 0}
        save()

        restore_cp = run_deployer(port, ["upload", "--reboot", "--save-type", "sram",
                                         "--no-shadow", str(restore)], timeout=240)
        (out / "restore.log").write_text(restore_cp.stdout + restore_cp.stderr, encoding="utf-8")
        restore_readback = out / "restore_readback.z64"
        restore_dump = run_deployer(port, ["dump", "0x00000000", hex(restore.stat().st_size),
                                           str(restore_readback)], timeout=240)
        (out / "restore_readback.log").write_text(restore_dump.stdout + restore_dump.stderr,
                                                  encoding="utf-8")
        restore_ok = (restore_cp.returncode == 0 and restore_dump.returncode == 0 and
                      restore_readback.is_file() and
                      zhash(restore_readback) == zhash(restore))
        meta["restore"] = {
            "rom": str(restore),
            "expected_sha256": zhash(restore),
            "upload_returncode": restore_cp.returncode,
            "readback_returncode": restore_dump.returncode,
            "readback_sha256": zhash(restore_readback) if restore_readback.is_file() else None,
            "status": "passed" if restore_ok else "failed",
            "completed_utc": utc(),
        }
        meta["upload_restore_completed"] = True
        save()

    verify_cp = subprocess.run(
        [sys.executable, str(verifier), "--log", str(out / "usb_guest_raw.txt"),
         "--case-list", str(case_list_path), "--build-receipt", str(receipt_path),
         "--rom", str(rom), "--asset", str(asset_path),
         "--output", str(out / "strict.json")],
        cwd=ROOT, text=True, capture_output=True, timeout=300)
    (out / "verifier.log").write_text(verify_cp.stdout + verify_cp.stderr, encoding="utf-8")
    strict = {}
    if (out / "strict.json").is_file():
        strict = json.loads((out / "strict.json").read_text(encoding="utf-8"))
    meta["strict_verification"] = {
        "returncode": verify_cp.returncode,
        "report": "strict.json",
        "report_sha256": zhash(out / "strict.json") if (out / "strict.json").is_file() else None,
        "passed": bool(strict.get("passed")),
        "errors": strict.get("errors", []),
    }
    terminal_ok = meta.get("terminal") == "DONE"
    readback_ok = meta.get("upload_readback", {}).get("status") == "passed"
    restore_ok = meta.get("restore", {}).get("status") == "passed"
    passed = bool(terminal_ok and readback_ok and restore_ok and
                  meta.get("uuid_marker_matches") and strict.get("passed") and
                  verify_cp.returncode == 0)
    meta["status"] = "complete" if passed else "failed"
    meta["passed"] = passed
    meta["finished_utc"] = utc()
    save()
    print(json.dumps({key: meta.get(key) for key in
                      ("status", "terminal", "console_identity", "rom_sha256",
                       "capture_sha256", "upload_readback", "restore",
                       "strict_verification")}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

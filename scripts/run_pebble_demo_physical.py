#!/usr/bin/env python3
"""One guarded Pebble-25M on-console generation run.

Uploads benchmarks/n64/pebble25_demo/pebble25_demo.z64 under the standard SC64
lock, captures the guest USB log passively while it generates, and stops as soon
as the guest emits its terminal PEBBLE_DONE row. There is no SRAM/telemetry read:
the ROM's evidence is its own printed rows, and polling the cart while a guest
runs is exactly what the sharing protocol forbids.

Evidence class: PHYSICAL. The guest prints its own CP0 tick counts; nothing here
derives timing from the host clock.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import sc64_live as live
from sc64_lock import require_rom_status, sc64_session

DONE = "T64BENCH,PEBBLE_DONE"
FAIL_RE = re.compile(r"^T64BENCH,PEBBLE_FAIL,|^T64BENCH,CRASH,")
CRASH_GRACE_SECONDS = 12.0


class GuestFailure(RuntimeError):
    """The guest reported a typed failure (or crashed) before completion."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def wait_for_done(proc, timeout, log, emit=print):
    """Read the USB pipe raw and return the terminal PEBBLE_DONE line.

    Same shape as the e2e decoder watcher: a timeout or EOF is not completion.
    A PEBBLE_FAIL row is raised immediately; a CRASH row is raised after the
    guest's reboot line or a short grace period, so a crashed ROM does not hold
    the console for the whole session.
    """
    deadline = time.monotonic() + timeout
    pending = ""
    terminal = None
    failure = None
    while time.monotonic() < deadline:
        ready, _, _ = select.select([proc.stdout.fileno()], [], [],
                                    max(0.0, min(0.25, deadline - time.monotonic())))
        if not ready:
            if proc.poll() is not None:
                break
            continue
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            break
        log.write(chunk.decode("utf-8", errors="replace"))
        log.flush()
        pending += chunk.decode("utf-8", errors="replace")
        while "\n" in pending:
            line, pending = pending.split("\n", 1)
            line = line.strip()
            if line.startswith(DONE):
                terminal = line
                break
            if failure is None and FAIL_RE.match(line):
                failure = line
                if line.startswith("T64BENCH,CRASH,"):
                    deadline = min(deadline, time.monotonic() + CRASH_GRACE_SECONDS)
                else:
                    raise GuestFailure(line)
        if terminal is not None:
            break
    if failure is not None and terminal is None:
        raise GuestFailure(failure)
    return terminal


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", required=True, type=Path, help="directory holding pebble25_demo.z64")
    ap.add_argument("--output", required=True, type=Path, help="create-only evidence directory")
    ap.add_argument("--wait-lock", type=float, default=900.0)
    ap.add_argument("--session-limit", type=float, default=1200.0)
    ap.add_argument("--expected-sha", default=None, help="assumed ROM sha256; refuse a mismatch")
    ap.add_argument("--pack-sha", default=None, help="pack sha256 for the receipt (informational)")
    args = ap.parse_args()

    live.guard()
    if not (0.0 < args.session_limit <= 1200.0):
        raise ValueError("session limit must be in (0, 1200] seconds")

    build = args.build.expanduser().resolve()
    out = args.output.expanduser().resolve()
    rom = build / "pebble25_demo.z64"
    if not rom.is_file():
        raise FileNotFoundError(rom)
    require_rom_status(rom)
    rom_sha = sha256(rom)
    if args.expected_sha and rom_sha != args.expected_sha:
        raise ValueError(f"ROM sha256 {rom_sha} != expected {args.expected_sha}")
    if out.exists():
        raise ValueError("physical evidence output is create-only")
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(rom, out / rom.name)
    if (build / "pebble25_demo.elf").is_file():
        shutil.copyfile(build / "pebble25_demo.elf", out / "pebble25_demo.elf")

    receipt: dict = {
        "schema": "pebble25-demo-run-v1",
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "rom_sha256": rom_sha,
        "pack_sha256": args.pack_sha,
        "physical_upload_performed": False,
        "physical_measurement_taken": False,
        "status": "starting",
        "session_limit_seconds": args.session_limit,
    }

    def save() -> None:
        receipt["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        (out / "run_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")

    save()
    proc = None
    start = time.monotonic()

    def emit(text: str, **kw) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    with sc64_session("Pebble-25M generation demo; <=20min; one ROM; read-only guest",
                      wait_timeout=args.wait_lock, hold_timeout=args.session_limit,
                      preflight_ping=True, teardown_reboot=True):
        try:
            port = live.choose_port()
            receipt["port"] = port
            save()
            # sc64deployer waits for stdin to close before starting the guest.
            cp = subprocess.run([str(live.DEPLOYER), "-p", port, "upload", "--reboot",
                                 "--no-shadow", str(rom)],
                                stdin=subprocess.PIPE, text=True, capture_output=True,
                                check=False, timeout=180)
            (out / "upload.log").write_text(cp.stdout + cp.stderr)
            live.print_cp(cp)
            if cp.returncode:
                raise RuntimeError(f"sc64deployer upload failed ({cp.returncode})")
            receipt["physical_upload_performed"] = True
            receipt["status"] = "uploaded"
            save()

            proc = live.debug_process(port)
            budget = min(1150.0, args.session_limit - (time.monotonic() - start) - 20.0)
            if budget <= 0:
                raise TimeoutError("no capture budget remains inside the session limit")
            with (out / "guest_usb.log").open("w") as log:
                terminal = wait_for_done(proc, budget, log, emit=emit)
            live.terminate_child(proc)
            proc = None
            if terminal is None:
                raise TimeoutError("guest did not emit PEBBLE_DONE inside the capture budget")
            receipt["terminal_usb_line"] = terminal
            receipt["passive_completion_observed"] = True
            receipt["physical_measurement_taken"] = True
            receipt["status"] = "complete"
            save()
            log_text = (out / "guest_usb.log").read_text(errors="replace")
            rows = [ln for ln in log_text.splitlines() if ln.startswith("T64BENCH,PEBBLE_")]
            summary = {
                "status": receipt["status"],
                "rom_sha256": rom_sha,
                "rows": len(rows),
                "prompts": [ln for ln in rows if ln.startswith("T64BENCH,PEBBLE_PROMPT,")],
                "done": terminal,
            }
            (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(json.dumps({"status": summary["status"], "rom_sha256": rom_sha,
                              "rows": len(rows), "evidence": str(out)}, indent=2), flush=True)
        except BaseException as exc:
            receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            save()
            raise
        finally:
            live.terminate_child(proc)
            receipt["completed_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
            receipt["locked_session_seconds"] = round(time.monotonic() - start, 3)
            save()


if __name__ == "__main__":
    main()

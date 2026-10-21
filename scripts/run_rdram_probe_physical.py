#!/usr/bin/env python3
"""HIL-only generic runner for the RDRAM probe ROMs (B-P1 rdram_probe, B-P2 rdram_geometry_probe).

Guard check -> sc64_session (lock, preflight, AUX-reboot teardown) -> upload ->
stream the USB debug log to DIR/usb_log.txt with host timestamps -> stop at
the done-prefix / ERROR / AUX_IDLE / timeout -> DIR/run_meta.json.
Operator-run only (needs the SC64 lock); never run from a worker.

B-P1: --done-prefix 'T64RDRAM,DONE'      B-P2: --done-prefix 'T64RDGEO,DONE'
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sc64_live as live  # noqa: E402
from sc64_lock import sc64_session  # noqa: E402

PT = ZoneInfo("America/Los_Angeles")
SCHEMA = "t64_rdram_probe_run_meta_v1"


def zhash(path: Path) -> str:
    cp = subprocess.run(["zhash", str(path)], check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return cp.stdout.split()[0]


def stamps() -> dict:
    now = dt.datetime.now(dt.timezone.utc)
    return {"utc": now.isoformat(), "pdt": now.astimezone(PT).isoformat()}


def deployer_version() -> str:
    try:
        cp = subprocess.run([str(live.DEPLOYER), "--version"], text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=10)
        return cp.stdout.strip() or f"rc={cp.returncode}"
    except Exception as exc:  # noqa: BLE001
        return f"unavailable: {exc}"


def reader(proc: subprocess.Popen, q: "queue.Queue[str | None]") -> None:
    for line in proc.stdout:  # type: ignore[union-attr]
        q.put(line)
    q.put(None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rom", type=Path, required=True)
    ap.add_argument("--expect-sha", required=True, help="expected ROM sha256 (from the build receipt)")
    ap.add_argument("--done-prefix", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--wait-lock", type=float, default=300.0)
    ap.add_argument("--session-limit", type=float, default=600.0)
    ap.add_argument("--save-type", default="sram")
    ap.add_argument("--purpose", default="read-only RDRAM timing", help="lock-log description (R-P3 writes RAS)")
    args = ap.parse_args()

    live.guard()
    rom = args.rom.resolve()
    digest = zhash(rom)
    if digest != args.expect_sha:
        raise SystemExit(f"ROM sha256 {digest} != --expect-sha {args.expect_sha}")
    out = args.output.resolve()
    if out.exists():
        raise SystemExit(f"capture is create-only; output exists: {out}")

    meta: dict = {"schema": SCHEMA, "rom": str(rom), "rom_sha256": digest, "done_prefix": args.done_prefix,
                  "host": platform.node(), "deployer_version": deployer_version(),
                  "session_limit_seconds": args.session_limit, "status": "starting"}
    t_start = time.monotonic()
    proc = None
    terminal = None
    with sc64_session(f"probe capture {rom.parent.name}/{rom.name}; <={int(args.session_limit)}s; {args.purpose}",
                      wait_timeout=args.wait_lock, hold_timeout=args.session_limit,
                      preflight_ping=True, teardown_reboot=True) as session:
        out.mkdir(parents=True, exist_ok=False)
        meta["start"] = stamps()

        def save() -> None:
            tmp = out / "run_meta.json.tmp"
            tmp.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            tmp.replace(out / "run_meta.json")

        save()
        try:
            meta["console_identity"] = session.identify()
            meta["console_id_expected"] = "SC64A9NQ69"
            port = live.choose_port()
            meta["port"] = port
            save()
            cp = live.deployer_cmd(port, ["upload", "--reboot", "--save-type", args.save_type, "--no-shadow", str(rom)],
                                   timeout=120)
            (out / "upload.log").write_text(cp.stdout + cp.stderr, encoding="utf-8")
            if cp.returncode:
                raise RuntimeError("SC64 upload failed; see upload.log")
            meta["uploaded"] = True
            save()

            proc = live.debug_process(port)
            q: "queue.Queue[str | None]" = queue.Queue()
            threading.Thread(target=reader, args=(proc, q), daemon=True).start()
            deadline = t_start + args.session_limit - 30
            error_token = args.done_prefix.split(",")[0] + ",ERROR"
            with (out / "usb_log.txt").open("w", encoding="utf-8") as log:
                while terminal is None:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        terminal = "TIMEOUT"
                        break
                    try:
                        line = q.get(timeout=min(left, 1.0))
                    except queue.Empty:
                        continue
                    if line is None:
                        terminal = "STREAM_CLOSED"
                        break
                    stamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")
                    log.write(f"{stamp} {line}")
                    log.flush()
                    sys.stdout.write(line)
                    if args.done_prefix in line:
                        terminal = "DONE"
                    elif error_token in line:
                        meta.setdefault("error_lines", []).append(line.strip())  # keep reading: the ROM may still print data
                    elif "AUX_IDLE" in line:
                        terminal = "AUX_IDLE"
                    elif "T64BENCH,CRASH_AUTO_REBOOT" in line:
                        # crash_recovery reboots into the same ROM, which repeats the crashing step until the session limit
                        # (R-P3 v3 capture 20261021-145457: 25 boots in 570 s); stop at the first one and let teardown park.
                        terminal = "CRASH"
                # drain briefly so AUX_IDLE / trailing lines are kept after DONE
                end = time.monotonic() + 3
                while time.monotonic() < end:
                    try:
                        line = q.get(timeout=0.5)
                    except queue.Empty:
                        break
                    if line is None:
                        break
                    log.write(f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='milliseconds')} {line}")
            meta["terminal"] = terminal
            meta["status"] = "captured" if terminal in ("DONE", "AUX_IDLE") else "failed"
        except BaseException as exc:
            meta.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            live.terminate_child(proc)
            meta["end"] = stamps()
            meta["locked_session_seconds"] = time.monotonic() - t_start
            meta["teardown"] = "AUX reboot on sc64_session exit"
            save()
    return 0 if meta["status"] == "captured" else 1


if __name__ == "__main__":
    raise SystemExit(main())

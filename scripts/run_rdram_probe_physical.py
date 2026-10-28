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
GENERIC_SCHEMA = "t64_rdram_probe_run_meta_v1"
STOCK_SCHEMA = "t64_rdram_probe_run_meta_v2"
ROM_SDRAM_ADDRESS = 0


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


def repo_commit() -> str:
    cp = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if cp.returncode:
        raise RuntimeError(f"cannot pin repository commit: {cp.stdout.strip()}")
    return cp.stdout.strip()


def reader(proc: subprocess.Popen, q: "queue.Queue[str | None]") -> None:
    for line in proc.stdout:  # type: ignore[union-attr]
        q.put(line)
    q.put(None)


def crc32_update(crc: int, data: bytes) -> int:
    crc ^= 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0xEDB88320 if crc & 1 else 0)
    return crc ^ 0xFFFFFFFF


def ras_fields(line: str) -> tuple[str, dict[str, str]]:
    parts = line.rstrip("\r\n").split(",")
    tag = parts[1] if len(parts) > 1 else ""
    fields: dict[str, str] = {}
    for item in parts[2:]:
        if "=" in item:
            key, value = item.split("=", 1)
            fields[key] = value
    return tag, fields


def verify_ras_capture(path: Path) -> dict:
    errors: list[str] = []
    crc = 0
    count = 0
    records: dict[str, list[dict[str, str]]] = {}
    done: dict[str, str] | None = None
    starts = 0
    tries = 0
    for raw in path.read_text(encoding="utf-8").splitlines(keepends=True):
        _, body = raw.split(" ", 1) if " " in raw else ("", raw)
        if not body.startswith("T64RAS,"):
            continue
        tag, fields = ras_fields(body)
        if tag == "DONE":
            if done is not None:
                errors.append("multiple DONE records")
            done = fields
            continue
        if tag == "START":
            starts += 1
            continue
        if tag == "TRY":
            tries += 1
            continue
        if tag == "ERROR" or tag == "AUX_IDLE":
            continue
        crc = crc32_update(crc, (body.rstrip("\r\n") + "\n").encode("utf-8"))
        count += 1
        records.setdefault(tag, []).append(fields)

    if starts != 1:
        errors.append(f"expected one START record, found {starts}")
    if done is None:
        errors.append("missing DONE record")
    else:
        if done.get("status") != "passed":
            errors.append(f"DONE status is {done.get('status', 'missing')}")
        if done.get("lines") != str(count):
            errors.append(f"DONE line count {done.get('lines', 'missing')} != {count}")
        if done.get("crc32", "").lower() != f"{crc:08x}":
            errors.append(f"DONE CRC {done.get('crc32', 'missing')} != {crc:08x}")

    meta = (records.get("META") or [{}])[0]
    addr = (records.get("ADDR") or [{}])[0]
    baseline = (records.get("BASELINE") or [{}])[0]
    canary = (records.get("ISLAND_CANARY") or [{}])[0]
    if meta.get("memory_size") != str(8 * 1024 * 1024):
        errors.append("expected 8 MiB RDRAM")
    if meta.get("pak") != "1":
        errors.append("capture is not the Pak configuration")
    address_limits = {
        "heap_end": 0x00080000,
        "text_end": 0x00080000,
        "data_end": 0x00080000,
        "bss_end": 0x00080000,
        "ovh_buf": 0x00080000,
        "canary": 0x00080000,
    }
    for key, limit in address_limits.items():
        try:
            if int(addr[key], 16) >= limit:
                errors.append(f"{key} is outside the chip-0 low-memory area")
        except (KeyError, ValueError):
            errors.append(f"missing or invalid ADDR.{key}")
    try:
        heap_top = int(addr["heap_top"], 16)
        stack = int(addr["stack"], 16)
        if heap_top != 0x00080000:
            errors.append(f"heap_top {heap_top:08x} != 00080000")
        if not 0x00080000 <= stack < 0x00200000:
            errors.append(f"stack {stack:08x} is outside chip 0")
    except (KeyError, ValueError):
        errors.append("missing or invalid heap_top/stack ADDR fields")

    regs = records.get("REG", [])
    expected_chips = {"0", "2", "4", "6"}
    if {r.get("chip") for r in regs} != expected_chips or len(regs) != 4:
        errors.append("REG inventory does not contain selectors 0, 2, 4, and 6 exactly once")
    for reg in regs:
        if reg.get("ras") != "040a1c10" or reg.get("expected") != "040a1c10" or reg.get("match") != "1":
            errors.append(f"selector {reg.get('chip', '?')} is not at the expected IPL3 RAS value")
    if baseline.get("read_only") != "1" or baseline.get("pass") != "1":
        errors.append("read-only baseline record is missing or failed")
    if canary.get("pass") != "1" or canary.get("words") != "64":
        errors.append("chip-0 canary check missing or failed")
    if tries:
        errors.append(f"read-only inventory unexpectedly contains {tries} timing-write TRY records")

    return {
        "schema": "t64-rdram-ras-strict-v1",
        "passed": not errors,
        "errors": errors,
        "emit_line_count": count,
        "emit_crc32": f"{crc:08x}",
        "done": done,
        "records": records,
        "checks": {
            "start_count": starts,
            "timing_write_try_count": tries,
            "selectors": sorted(expected_chips),
            "safe_island": addr,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rom", type=Path, required=True)
    ap.add_argument("--expect-sha", required=True, help="expected ROM sha256 (from the build receipt)")
    ap.add_argument("--done-prefix", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--build-receipt", type=Path,
                    help="stock-probe build_receipt.json; required for a T64RDRAMSTOCK run")
    ap.add_argument("--wait-lock", type=float, default=300.0)
    ap.add_argument("--session-limit", type=float, default=600.0)
    ap.add_argument("--save-type", default="sram")
    ap.add_argument("--purpose", default="read-only RDRAM timing", help="lock-log description (R-P3 writes RAS)")
    args = ap.parse_args()

    live.guard()
    is_stock_probe = args.done_prefix == "T64RDRAMSTOCK,DONE"
    rom = args.rom.resolve()
    digest = zhash(rom)
    if digest != args.expect_sha:
        raise SystemExit(f"ROM sha256 {digest} != --expect-sha {args.expect_sha}")
    build_receipt_path = None
    build_receipt_sha = None
    build_receipt = None
    runner_sha = None
    if is_stock_probe:
        if args.build_receipt is None:
            raise SystemExit("--build-receipt is required for the stock RDRAM probe")
        build_receipt_path = args.build_receipt.resolve()
        build_receipt = json.loads(build_receipt_path.read_text(encoding="utf-8"))
        build_receipt_sha = zhash(build_receipt_path)
        runner_sha = zhash(Path(__file__).resolve())
        receipt_rom = Path(str(build_receipt.get("rom", "")))
        if (build_receipt.get("schema") != "t64_rdram_stock_build_receipt_v1" or
                build_receipt.get("dirty_sources") is not False or
                receipt_rom.resolve() != rom or
                build_receipt.get("rom_sha256") != digest or
                int(build_receipt.get("rom_bytes", -1)) != rom.stat().st_size or
                build_receipt.get("physical_runner_path") != "scripts/run_rdram_probe_physical.py" or
                build_receipt.get("physical_runner_sha256") != runner_sha or
                not isinstance(build_receipt.get("source_commit_full"), str) or
                len(build_receipt["source_commit_full"]) != 40):
            raise SystemExit("build receipt does not match the clean ROM and physical runner")
    out = args.output.resolve()
    if out.exists():
        raise SystemExit(f"capture is create-only; output exists: {out}")

    meta: dict = {"schema": STOCK_SCHEMA if is_stock_probe else GENERIC_SCHEMA,
                  "rom": str(rom), "rom_sha256": digest, "done_prefix": args.done_prefix,
                  "host": platform.node(), "deployer_version": deployer_version(),
                  "session_limit_seconds": args.session_limit, "status": "starting"}
    if is_stock_probe:
        meta.update(rom_bytes=rom.stat().st_size, repo_commit=repo_commit(),
                    candidate_source_commit=build_receipt["source_commit_full"],
                    build_receipt_path=str(build_receipt_path),
                    build_receipt_sha256=build_receipt_sha,
                    runner_path=build_receipt["physical_runner_path"], runner_sha256=runner_sha,
                    uploaded=False, physical_run_performed=False)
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
            upload_log = out / "upload.log"
            upload_log.write_text(cp.stdout + cp.stderr, encoding="utf-8")
            if is_stock_probe:
                meta["upload"] = {"returncode": cp.returncode,
                                  "status": "passed" if cp.returncode == 0 else "failed",
                                  "log_path": upload_log.name, "log_sha256": zhash(upload_log),
                                  "log_bytes": upload_log.stat().st_size}
            if cp.returncode:
                save()
                raise RuntimeError("SC64 upload failed; see upload.log")
            if is_stock_probe:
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
            capture_log = out / "usb_log.txt"
            if is_stock_probe:
                meta["capture_log"] = {"path": capture_log.name, "sha256": zhash(capture_log),
                                       "bytes": capture_log.stat().st_size}
                live.terminate_child(proc)
                proc = None

                # Read back after capture so the transfer proof does not overlap
                # or perturb the measured ROM run.
                readback_path = out / "uploaded_rom_readback.z64"
                readback_log = out / "readback.log"
                readback_cp = live.deployer_cmd(
                    port,
                    ["dump", "0x00000000", hex(rom.stat().st_size), str(readback_path)],
                    timeout=120,
                )
                readback_log.write_text(readback_cp.stdout + readback_cp.stderr, encoding="utf-8")
                readback_exists = readback_path.is_file()
                readback_bytes = readback_path.stat().st_size if readback_exists else 0
                readback_sha = zhash(readback_path) if readback_exists else ""
                readback_ok = (readback_cp.returncode == 0 and readback_exists and
                               readback_bytes == rom.stat().st_size and readback_sha == digest)
                meta["upload_readback"] = {
                    "returncode": readback_cp.returncode,
                    "status": "passed" if readback_ok else "failed",
                    "address": ROM_SDRAM_ADDRESS,
                    "path": readback_path.name,
                    "sha256": readback_sha,
                    "bytes": readback_bytes,
                    "log_path": readback_log.name,
                    "log_sha256": zhash(readback_log),
                    "log_bytes": readback_log.stat().st_size,
                }
                if not readback_ok:
                    save()
                    raise RuntimeError("SC64 ROM readback differs from the final local image; see readback.log")

                meta["physical_run_performed"] = terminal == "DONE"
                meta["status"] = "captured" if terminal in ("DONE", "AUX_IDLE") else "failed"
            else:
                meta["status"] = "captured" if terminal in ("DONE", "AUX_IDLE") else "failed"
            if args.done_prefix == "T64RAS,DONE":
                strict = verify_ras_capture(out / "usb_log.txt")
                strict_tmp = out / "strict.json.tmp"
                strict_tmp.write_text(json.dumps(strict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                strict_tmp.replace(out / "strict.json")
                meta["strict_report"] = "strict.json"
                meta["strict_passed"] = strict["passed"]
                if not strict["passed"]:
                    meta["status"] = "failed"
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

#!/usr/bin/env python3
"""Run the SD/PI streaming ROMs on SC64, capturing USB output and SRAM evidence.

The guest only reads the microSD. P-B writes cart SDRAM at 0x11000000, which
must remain above the ROM and DFS image. All device work stays inside
sc64_session; host capture is passive until the guest reports its SRAM flush.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from sc64_lock import sc64_session, require_rom_status

DEPLOYER = ROOT / "dist/summercart64_payload/host-tools/sc64deployer"
EXTRACTOR = ROOT / "benchmarks/n64/extract_hardware_telemetry.py"
RESET = ROOT / "scripts/sc64_console_reset.py"
RESULTS = ROOT / "benchmarks/n64/results/physical-sc64/sd-streaming-20261017"
ROM_DIR = RESULTS / "roms"
TICKS_PER_SECOND = 46_875_000
MODE_IDS = {
    "pa": "t64rom1:sdstream-pa-20261017v2",
    "pb": "t64rom1:sdstream-pb-20261017v2",
    "pc": "t64rom1:sdstream-pc-20261017v2",
}
TERMINAL_RE = re.compile(
    r"^T64BENCH,SAVE_DMA_COMPLETE,(DONE|INCOMPLETE_TRUNCATED)(?:,.*)?$"
)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_ports() -> tuple[str, str]:
    result = subprocess.run(
        [str(DEPLOYER), "list"],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    bulk = re.search(r"at port \[(ftdi://[^\]]+)\]", result.stdout)
    serial = re.search(r"at port \[(serial://[^\]]+cu\.usbserial[^\]]*)\]", result.stdout)
    if not serial:
        serial = re.search(r"at port \[(serial://[^\]]+)\]", result.stdout)
    if not bulk or not serial:
        raise RuntimeError(f"Could not identify SC64 FTDI and serial ports:\n{result.stdout}")
    return bulk.group(1), serial.group(1)


def wait_for_guest(proc: subprocess.Popen, timeout: float, log) -> str | None:
    deadline = time.monotonic() + timeout
    pending = ""
    terminal = None
    while time.monotonic() < deadline:
        ready, _, _ = select.select(
            [proc.stdout.fileno()],
            [],
            [],
            max(0.0, min(0.25, deadline - time.monotonic())),
        )
        if not ready:
            if proc.poll() is not None:
                break
            continue
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            break
        text = chunk.decode("utf-8", errors="replace")
        log.write(text)
        log.flush()
        sys.stdout.write(text)
        sys.stdout.flush()
        pending += text
        while "\n" in pending:
            line, pending = pending.split("\n", 1)
            match = TERMINAL_RE.fullmatch(line.strip())
            if match:
                terminal = line.strip()
                break
        if terminal:
            break
    if pending:
        log.write(pending)
        log.flush()
    return terminal


def stop_debug(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3)


def download_and_extract(ftdi_port: str, run_dir: Path) -> dict:
    capture_dir = run_dir / "capture"
    capture_dir.mkdir(parents=True, exist_ok=True)
    save_path = capture_dir / "telemetry.sav"
    dl = subprocess.run(
        [str(DEPLOYER), "-p", ftdi_port, "download", "save", str(save_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    (capture_dir / "download.log").write_text(dl.stdout + dl.stderr)
    if dl.returncode:
        raise RuntimeError(f"SC64 SRAM download failed ({dl.returncode})")

    telemetry_path = capture_dir / "telemetry.txt"
    extracted = subprocess.run(
        [
            sys.executable,
            str(EXTRACTOR),
            str(save_path),
            "--allow-partial",
            "-o",
            str(telemetry_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    (capture_dir / "extractor.log").write_text(extracted.stdout + extracted.stderr)
    if extracted.returncode:
        raise RuntimeError(f"SRAM telemetry extraction failed ({extracted.returncode})")
    return {
        "save_path": str(save_path.relative_to(run_dir)),
        "telemetry_path": str(telemetry_path.relative_to(run_dir)),
        "telemetry_text": telemetry_path.read_text(errors="replace"),
    }


def filtered_raw_lines(guest_log: str) -> list[str]:
    return [
        line.strip()
        for line in guest_log.splitlines()
        if line.strip().startswith("T64RAW,")
    ]


def key_value_fields(fields: list[str]) -> dict[str, str]:
    values = {}
    for field in fields:
        key, sep, value = field.partition("=")
        if sep:
            values[key] = value
    return values


def distribution(ticks: list[int]) -> dict:
    if not ticks:
        return {"n": 0}
    ordered = sorted(ticks)

    def nearest_rank(q: float) -> int:
        return ordered[max(0, math.ceil(q * len(ordered)) - 1)]

    def us(value: float) -> float:
        return value * 1_000_000 / TICKS_PER_SECOND

    mean = sum(ordered) / len(ordered)
    p50 = nearest_rank(0.50)
    p99 = nearest_rank(0.99)
    maximum = ordered[-1]
    return {
        "n": len(ordered),
        "mean_ticks": mean,
        "p50_ticks": p50,
        "p99_ticks": p99,
        "max_ticks": maximum,
        "mean_us": us(mean),
        "p50_us": us(p50),
        "p99_us": us(p99),
        "max_us": us(maximum),
    }


def parse_pa(raw: list[str]) -> tuple[dict, dict]:
    meta = {}
    samples: dict[str, list[dict]] = {}
    tokens: dict[str, list[int]] = {}
    for line in raw:
        fields = line.split(",")
        if fields[1] == "PA_META":
            meta = key_value_fields(fields[2:])
        elif fields[1] == "PA_SAMPLE" and len(fields) == 11:
            condition = fields[2]
            samples.setdefault(condition, []).append(
                {
                    "index": int(fields[3]),
                    "round": int(fields[4]),
                    "lba": int(fields[5]),
                    "ticks": int(fields[6]),
                    "rc": int(fields[7]),
                    "pi_window_ticks": int(fields[8]),
                    "rsp_active_start": int(fields[9]),
                    "rsp_active_end": int(fields[10]),
                }
            )
        elif fields[1] == "PA_TOKEN" and len(fields) == 10:
            tokens.setdefault(fields[2], []).append(int(fields[5]))
    summaries = {
        condition: distribution([row["ticks"] for row in rows])
        for condition, rows in sorted(samples.items())
    }
    first_lba = int(meta.get("range_first_lba", "0"))
    range_sectors = int(meta.get("range_sectors", "0"))
    valid_samples = all(row["rc"] == 0 for rows in samples.values() for row in rows)
    in_range = all(
        first_lba <= row["lba"] < first_lba + range_sectors
        for rows in samples.values()
        for row in rows
    )
    checks = {
        "sample_count_per_condition": {
            name: len(rows) for name, rows in sorted(samples.items())
        },
        "all_conditions_have_2000_samples": set(samples) == {
            "isolated", "rsp", "pi", "rsp_pi"
        } and all(len(rows) == 2000 for rows in samples.values()),
        "token_reads_per_condition": {
            name: len(rows) for name, rows in sorted(tokens.items())
        },
        "eight_token_reads_each_condition": set(tokens) == {
            "isolated", "rsp", "pi", "rsp_pi"
        } and all(len(rows) == 8 for rows in tokens.values()),
        "range_at_least_1gib": range_sectors * 512 >= 1024**3,
        "all_samples_inside_declared_range": in_range,
        "all_sd_reads_succeeded": valid_samples,
    }
    return (
        {
            "metadata": meta,
            "condition_latency": summaries,
            "token_start_latency": {
                condition: distribution(ticks)
                for condition, ticks in sorted(tokens.items())
            },
        },
        checks,
    )


def parse_pb(raw: list[str]) -> tuple[dict, dict]:
    pilot = None
    stages = []
    for line in raw:
        fields = line.split(",")
        if fields[1] == "PB_PILOT" and len(fields) == 9:
            pilot = {
                "bytes": int(fields[2]),
                "ticks": int(fields[3]),
                "commands": int(fields[4]),
                "verify_ok": int(fields[5]),
                "crc_sd": fields[6],
                "crc_cart": fields[7],
                "mismatch_offset": int(fields[8]),
            }
        elif fields[1] == "PB_STAGE" and len(fields) == 13:
            bytes_count = int(fields[2])
            ticks = int(fields[4])
            stages.append(
                {
                    "bytes": bytes_count,
                    "attempt": int(fields[3]),
                    "ticks": ticks,
                    "commands": int(fields[5]),
                    "rsp_repeats": int(fields[6]),
                    "rsp_active_at_stage_end": int(fields[7]),
                    "rsp_ticks_including_drain": int(fields[8]),
                    "verify_ok": int(fields[9]),
                    "crc_sd": fields[10],
                    "crc_cart": fields[11],
                    "mismatch_offset": int(fields[12]),
                    "decimal_mb_per_second": (
                        bytes_count * TICKS_PER_SECOND / ticks / 1_000_000
                        if ticks else None
                    ),
                }
            )
    accepted_sizes = {stage["bytes"] for stage in stages if
        stage["verify_ok"] == 1 and stage["rsp_active_at_stage_end"] == 1}
    checks = {
        "pilot_readback_verified": bool(
            pilot and pilot["verify_ok"] == 1 and
            pilot["crc_sd"] == pilot["crc_cart"] and
            pilot["mismatch_offset"] == 0xFFFFFFFF
        ),
        "verified_rsp_overlap_sizes": sorted(accepted_sizes),
        "all_three_sizes_verified_with_rsp_active": {
            1 * 1024**2, 4 * 1024**2, 16 * 1024**2
        }.issubset(accepted_sizes),
        "all_valid_stage_crc_pairs_match": all(
            stage["verify_ok"] != 1 or stage["crc_sd"] == stage["crc_cart"]
            for stage in stages
        ),
    }
    return {"pilot": pilot, "stage_attempts": stages}, checks


def parse_pc(raw: list[str]) -> tuple[dict, dict]:
    meta = {}
    baselines: dict[tuple[int, int], int] = {}
    samples = []
    for line in raw:
        fields = line.split(",")
        if fields[1] == "PC_META":
            meta = key_value_fields(fields[2:])
        elif fields[1] == "PC_PI_BASE" and len(fields) == 5:
            baselines[(int(fields[2]), int(fields[3]))] = int(fields[4])
        elif fields[1] == "PC_SAMPLE" and len(fields) == 15:
            size = int(fields[2])
            total_ticks = int(fields[4])
            pi_ticks = int(fields[5])
            rsp_base = int(fields[6])
            rsp_overlap = int(fields[7])
            samples.append(
                {
                    "bytes": size,
                    "sample": int(fields[3]),
                    "total_ticks": total_ticks,
                    "pi_only_ticks": pi_ticks,
                    "rsp_baseline_ticks": rsp_base,
                    "rsp_overlap_ticks": rsp_overlap,
                    "rsp_slowdown_ratio": rsp_overlap / rsp_base if rsp_base else None,
                    "repeats_per_segment": int(fields[8]),
                    "segments": int(fields[9]),
                    "verify_ok": int(fields[10]),
                    "crc_source": [fields[11], fields[13]],
                    "crc_buffer": [fields[12], fields[14]],
                    "overlap_decimal_mb_per_second": (
                        size * TICKS_PER_SECOND / total_ticks / 1_000_000
                        if total_ticks else None
                    ),
                    "pi_only_decimal_mb_per_second": (
                        size * TICKS_PER_SECOND / pi_ticks / 1_000_000
                        if pi_ticks else None
                    ),
                }
            )
    by_size = {}
    for sample in samples:
        by_size.setdefault(sample["bytes"], []).append(sample)
    size_summaries = {}
    for size, rows in sorted(by_size.items()):
        size_summaries[str(size)] = {
            "samples": len(rows),
            "mean_overlap_decimal_mb_per_second": sum(
                row["overlap_decimal_mb_per_second"] or 0 for row in rows
            ) / len(rows),
            "mean_pi_only_decimal_mb_per_second": sum(
                row["pi_only_decimal_mb_per_second"] or 0 for row in rows
            ) / len(rows),
            "mean_rsp_slowdown_ratio": sum(
                row["rsp_slowdown_ratio"] or 0 for row in rows
            ) / len(rows),
        }
    checks = {
        "baseline_rows": len(baselines),
        "15_pi_only_baselines": len(baselines) == 15,
        "sample_count_per_size": {
            str(size): len(rows) for size, rows in sorted(by_size.items())
        },
        "five_sizes_with_three_samples": len(by_size) == 5 and
            all(len(rows) == 3 for rows in by_size.values()),
        "all_pi_dma_samples_byte_verified": len(samples) == 15 and
            all(row["verify_ok"] == 1 and
                row["crc_source"] == row["crc_buffer"] for row in samples),
    }
    return {
        "metadata": meta,
        "logical_block_summaries": size_summaries,
        "pi_only_baselines": [
            {"bytes": size, "sample": sample, "ticks": ticks}
            for (size, sample), ticks in sorted(baselines.items())
        ],
        "samples": samples,
    }, checks


def parse_telemetry(mode: str, raw: list[str], telemetry: str) -> tuple[dict, dict]:
    build_id = None
    for line in telemetry.splitlines():
        if line.startswith("META,rom_build_id="):
            build_id = line.partition("=")[2].strip()
            break
    if mode == "pa":
        parsed, checks = parse_pa(raw)
    elif mode == "pb":
        parsed, checks = parse_pb(raw)
    else:
        parsed, checks = parse_pc(raw)
    return {"rom_build_id": build_id, "probe": parsed}, checks


def reset_console(timeout: float) -> dict:
    result = subprocess.run(
        [
            sys.executable,
            str(RESET),
            "--wait-timeout",
            str(timeout),
            "--quiet",
        ],
        capture_output=True,
        text=True,
        timeout=45,
    )
    return {
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


def save_summary(receipts: list[dict]) -> Path:
    summary = {
        "evidence_class": "MEASURED-PHYS",
        "updated_utc": utc_now(),
        "modes": receipts,
    }
    summary_path = RESULTS / "latest_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary_path


def run_mode(
    mode: str,
    args,
    reboot: bool = True,
    ports: tuple[str, str] | None = None,
    ready_prompt: bool = False,
) -> dict:
    rom = ROM_DIR / f"sd_streaming_probe_{mode}.z64"
    if not rom.is_file():
        raise FileNotFoundError(f"Required mode ROM is missing: {rom}")
    require_rom_status(rom)
    rom_sha = sha256(rom)
    rom_bytes = rom.stat().st_size
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_dir = RESULTS / mode / stamp
    run_dir.mkdir(parents=True, exist_ok=False)
    rom_copy = run_dir / rom.name
    rom_copy.write_bytes(rom.read_bytes())
    receipt = {
        "evidence_class": "MEASURED-PHYS",
        "mode": mode,
        "started_utc": utc_now(),
        "run_status": "started",
        "terminal_marker": None,
        "rom": {
            "build_id": MODE_IDS[mode],
            "path": str(rom_copy.relative_to(ROOT)),
            "sha256": rom_sha,
            "bytes": rom_bytes,
        },
        "host_safety": {
            "sc64_session_required": True,
            "microSD_access": "read-only",
            "cart_sdram_write": (
                "P-B only, guest scratch base 0x11000000"
                if mode == "pb" else "none"
            ),
        },
        "artifacts": {"guest_usb_log": "guest_usb.log"},
        "errors": [],
    }
    if mode == "pb":
        receipt["host_safety"]["rom_below_cart_staging_start"] = (
            rom_bytes < 16 * 1024 * 1024
        )
    guest_path = run_dir / "guest_usb.log"
    terminal = None
    acquired = False
    try:
        with sc64_session(
            f"sd-streaming-probe-{mode}",
            wait_timeout=args.wait_lock,
            hold_timeout=args.timeout + 180.0,
            preflight_ping=False,
            teardown_reboot=False,
        ):
            acquired = True
            if ports:
                ftdi_port, serial_port = ports
            else:
                ftdi_port, serial_port = discover_ports()
            receipt["ports_discovered"] = True
            upload_cmd = [
                str(DEPLOYER),
                "-p",
                ftdi_port,
                "upload",
                "--save-type",
                "sram",
                "--no-shadow",
            ]
            if reboot:
                upload_cmd.append("--reboot")
            upload_cmd.append(str(rom))
            upload = subprocess.run(
                upload_cmd,
                capture_output=True,
                text=True,
                timeout=60,
            )
            (run_dir / "upload.log").write_text(upload.stdout + upload.stderr)
            if upload.returncode:
                raise RuntimeError(f"ROM upload failed ({upload.returncode}): {upload.stderr or upload.stdout}")
            debug = subprocess.Popen(
                [str(DEPLOYER), "-p", serial_port, "debug", "--no-writeback"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
            )
            if ready_prompt:
                print("READY_FOR_OWNER_RESET", flush=True)
            try:
                with guest_path.open("w") as log:
                    terminal = wait_for_guest(debug, args.timeout, log)
            finally:
                stop_debug(debug)
            receipt["terminal_marker"] = terminal
            if terminal:
                capture = download_and_extract(ftdi_port, run_dir)
                telemetry = capture.pop("telemetry_text")
                receipt["artifacts"].update(capture)
                guest_text = guest_path.read_text(errors="replace")
                raw = filtered_raw_lines(guest_text)
                raw_path = run_dir / "raw_telemetry.txt"
                raw_path.write_text("\n".join(raw) + ("\n" if raw else ""))
                receipt["artifacts"]["raw_telemetry"] = "raw_telemetry.txt"
                parsed, checks = parse_telemetry(mode, raw, telemetry)
                receipt["parsed_evidence"] = parsed
                receipt["validation"] = checks
                if parsed["rom_build_id"] != MODE_IDS[mode]:
                    receipt["errors"].append(
                        "Extracted SRAM ROM build ID did not match the selected ROM."
                    )
                if terminal.endswith(",DONE") or ",DONE," in terminal:
                    receipt["run_status"] = "complete"
                else:
                    receipt["run_status"] = "partial"
            else:
                receipt["run_status"] = "blocked"
                receipt["errors"].append(
                    f"No SAVE_DMA_COMPLETE marker within {args.timeout:g} seconds."
                )
    except Exception as exc:
        receipt["run_status"] = "blocked"
        receipt["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        if guest_path.exists():
            raw = filtered_raw_lines(guest_path.read_text(errors="replace"))
            raw_path = run_dir / "raw_telemetry.txt"
            raw_path.write_text("\n".join(raw) + ("\n" if raw else ""))
            receipt["artifacts"]["raw_telemetry"] = "raw_telemetry.txt"
            receipt["raw_telemetry_line_count"] = len(raw)
        receipt["finished_utc"] = utc_now()
        receipt["artifacts"]["guest_usb_log_bytes"] = (
            guest_path.stat().st_size if guest_path.exists() else 0
        )

    # Do not invoke reset_console: leave guest in its terminal idle loop so
    # the next ROM upload can warm-reboot via AUX without returning to the menu.
    receipt_path = run_dir / "receipt.json"
    receipt["artifacts"]["receipt"] = str(receipt_path.relative_to(ROOT))
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(
        f"{mode}: {receipt['run_status']} "
        f"terminal={receipt['terminal_marker'] or 'none'} "
        f"receipt={receipt_path}",
        flush=True,
    )
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["pa", "pb", "pc", "all"], default="all")
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--wait-lock", type=float, default=300.0)
    parser.add_argument(
        "--staged-chain",
        action="store_true",
        help="Stage P-A without reboot, prompt for owner reset, then chain P-B and P-C via AUX reboot",
    )
    parser.add_argument(
        "--no-reboot",
        action="store_true",
        help="Do not send reboot command on upload (wait for physical reset)",
    )
    args = parser.parse_args()
    if not 0 < args.timeout <= 1800:
        raise SystemExit("--timeout must be between 0 and 1800 seconds")
    if not 0 <= args.wait_lock <= 1800:
        raise SystemExit("--wait-lock must be between 0 and 1800 seconds")

    RESULTS.mkdir(parents=True, exist_ok=True)

    if args.staged_chain:
        for mode in ("pa", "pb", "pc"):
            require_rom_status(ROM_DIR / f"sd_streaming_probe_{mode}.z64")
        receipts = []
        with sc64_session(
            "sd-streaming-staged-chain",
            wait_timeout=args.wait_lock,
            hold_timeout=args.timeout * 3 + 600.0,
            preflight_ping=False,
            teardown_reboot=False,
        ):
            ftdi_port, serial_port = discover_ports()

            # Step 1: P-A without reboot, prompt owner reset
            print("=== Step 1A: Deploying P-A (waiting for owner physical reset) ===", flush=True)
            r_pa = run_mode("pa", args, reboot=False, ports=(ftdi_port, serial_port), ready_prompt=True)
            receipts.append(r_pa)
            if r_pa.get("run_status") != "complete":
                print(f"P-A did not complete successfully (status={r_pa.get('run_status')}); halting chain.", file=sys.stderr, flush=True)
                save_summary(receipts)
                return 1

            print("=== P-A complete! Chaining P-B via AUX reboot ===", flush=True)

            # Step 2: P-B with upload + AUX reboot
            r_pb = run_mode("pb", args, reboot=True, ports=(ftdi_port, serial_port), ready_prompt=False)
            receipts.append(r_pb)
            if r_pb.get("run_status") != "complete":
                print(f"P-B did not complete successfully (status={r_pb.get('run_status')}); halting chain.", file=sys.stderr, flush=True)
                save_summary(receipts)
                return 1

            print("=== P-B complete! Chaining P-C via AUX reboot ===", flush=True)

            # Step 3: P-C with upload + AUX reboot
            r_pc = run_mode("pc", args, reboot=True, ports=(ftdi_port, serial_port), ready_prompt=False)
            receipts.append(r_pc)
            if r_pc.get("run_status") != "complete":
                print(f"P-C did not complete successfully (status={r_pc.get('run_status')}); halting chain.", file=sys.stderr, flush=True)
                save_summary(receipts)
                return 1

            print("=== All three probes (P-A, P-B, P-C) complete successfully! ===", flush=True)
            save_summary(receipts)
            return 0

    modes = ["pa", "pb", "pc"] if args.mode == "all" else [args.mode]
    receipts = []
    reboot = not args.no_reboot
    for mode in modes:
        try:
            receipts.append(run_mode(mode, args, reboot=reboot, ready_prompt=args.no_reboot))
        except Exception as exc:
            print(f"{mode}: blocked before device run: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
            receipts.append(
                {
                    "evidence_class": "MEASURED-PHYS",
                    "mode": mode,
                    "run_status": "blocked",
                    "errors": [f"{type(exc).__name__}: {exc}"],
                }
            )
    save_summary(receipts)
    return 0 if all(r.get("run_status") == "complete" for r in receipts) else 1


if __name__ == "__main__":
    sys.exit(main())

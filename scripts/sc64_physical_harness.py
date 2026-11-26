#!/usr/bin/env python3
"""Tensor64 physical-N64/SummerCart64 build, deploy, capture, and analysis harness.

Policy: never scrape SRAM/cart SDRAM while a timed benchmark is running.
Capture only after the ROM has completed or visibly crashed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

from sc64_capture_status import (classify_extractor, classify_raw_sram,
                                 rom_build_ids_from_bytes,
                                 rom_build_ids_from_telemetry,
                                 rom_telemetry_association)
from sc64_hold import require_console_hold
from sc64_lock import SC64LockError, acquire_sc64_lock, release_sc64_lock, require_rom_status

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks" / "n64"
DIST = ROOT / "dist" / "summercart64_payload"
DEPLOYER = DIST / "host-tools" / "sc64deployer"
EXTRACTOR = BENCH / "extract_hardware_telemetry.py"
GUARD = ROOT / "scripts" / "check_upstream_main_only.sh"
T64_WORK = Path(os.environ.get("T64_WORK", "/Volumes/NVM/AI Coding Projects/Tensor64-work"))
CAPTURE_ROOT = T64_WORK / "physical-captures"
TICKS_PER_SECOND = 46_875_000
ARES = Path("/Applications/ares.app/Contents/MacOS/ares")
ARES_ROOT = Path("/tmp/ares_runs")


def guard() -> None:
    # The main-only check is a status report, not a gate (AGENTS.md): warn and continue.
    cp = subprocess.run([str(GUARD)], cwd=ROOT, text=True, capture_output=True)
    if cp.returncode:
        print(f"warning: main-only status check failed (not a gate):\n{cp.stdout}{cp.stderr}", file=sys.stderr)


def guard_repo_path(path: Path) -> None:
    try:
        path.expanduser().resolve().relative_to(ROOT)
    except ValueError:
        return
    guard()


def run(argv: list[str], *, cwd: Path | None = None, check: bool = True,
        env: dict[str, str] | None = None,
        timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv, cwd=cwd or ROOT, check=check, env=env, timeout=timeout,
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )


def sc64_serial_port() -> str:
    ports = sorted(glob.glob("/dev/cu.usbserial-SC64*"))
    if len(ports) != 1:
        found = ", ".join(ports) if ports else "none"
        raise SystemExit(f"Expected exactly one SC64 serial port; found: {found}")
    return ports[0]


def sc64_port_holder(port: str) -> str:
    cp = run(["lsof", "-n", "-P", port], check=False)
    lines = cp.stdout.strip().splitlines()
    return "\n".join(lines[1:]) if len(lines) > 1 else ""


def require_sc64_port_free() -> str:
    require_console_hold("sc64_physical_harness")
    port = sc64_serial_port()
    held = sc64_port_holder(port)
    if held:
        raise SystemExit(
            "SC64 serial port is already owned; refusing to queue behind a stale "
            f"process.\n{held}"
        )
    return port


def deployer_argv(port: str, *args: str, serial: bool = False) -> list[str]:
    """Build a deployer command.

    Bulk ROM/save transfers use libftdi by default: on this Mac it is orders of
    magnitude faster than the tty backend.  The explicit serial backend remains
    available for diagnostics/fallback and sc64_live.py owns AUX control.
    """
    if serial:
        return [str(DEPLOYER), "-p", f"serial://{port}", *args]
    return [str(DEPLOYER), *args]


def start_ares_smoke(rom: Path, label: str) -> tuple[subprocess.Popen[str], Path]:
    if not ARES.exists():
        raise SystemExit(f"Ares not found at {ARES}")
    run_dir = ARES_ROOT / label
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    copied = run_dir / f"{label}.z64"
    shutil.copy2(rom, copied)
    log = run_dir / f"{label}.log"
    stream = log.open("w", encoding="utf-8")
    proc = subprocess.Popen([
        str(ARES), "--system", "Nintendo 64", "--no-file-prompt",
        "--setting", "Audio/Driver=None",
        "--setting", "Video/Driver=Metal",
        "--setting", "Video/Blocking=false",
        "--setting", "Video/ThreadedRenderer=true",
        "--setting", "Input/Defocus=Block",
        "--setting", "Nintendo64/ExpansionPak=true",
        copied.name,
    ], cwd=run_dir, text=True, stdout=stream, stderr=subprocess.STDOUT)
    stream.close()
    return proc, log


def finish_ares_smoke(proc: subprocess.Popen[str], log: Path,
                      timeout: float = 20.0,
                      require_complete: bool = False) -> tuple[str, str]:
    """Wait for useful Ares evidence, then stop the emulator.

    "startup" means the guest reached a durable telemetry write.  "complete"
    requires a semantic completion marker.  A startup smoke is useful during a
    fast physical upload but must never be reported as a complete ROM pass.
    """
    import time

    deadline = time.monotonic() + timeout
    evidence = ""
    verdict = "timeout"
    try:
        while time.monotonic() < deadline:
            if log.exists():
                evidence = log.read_text(encoding="utf-8", errors="replace")
                if "T64BENCH,SMOL_ERROR" in evidence or "TENSOR64 CPU EXCEPTION" in evidence:
                    verdict = "failed"
                    break
                complete = (
                    "T64BENCH,SAVE_DMA_COMPLETE,DONE" in evidence
                    or "T64BENCH,SMOL_RUN_DONE,1" in evidence
                    or "T64BENCH,DONE" in evidence
                )
                startup = (
                    "T64BENCH,SAVE_DMA_COMPLETE,RUN" in evidence
                    or complete
                )
                if complete:
                    verdict = "complete"
                    break
                if startup and not require_complete:
                    verdict = "startup"
                    break
            if proc.poll() is not None:
                verdict = "exited"
                break
            time.sleep(0.25)
        return evidence, verdict
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def digest(path: Path) -> str:
    guard_repo_path(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_info(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {"raw": text}
    patterns = {
        "firmware": r"Firmware version:\s+(\S+)",
        "boot_mode": r"Boot mode:\s+(.+)",
        "save_type": r"Save type:\s+(.+)",
        "pi_io": r"PI I/O access:\s+(.+)",
        "pi_fifo_flags": r"PI FIFO flags:\s+(.+)",
        "cic_step": r"Current CIC step:\s+(.+)",
        "voltage_v": r"Diagnostic data:\s+([0-9.]+) V",
        "temperature_c": r"Diagnostic data:\s+[0-9.]+ V / ([0-9.]+) °C",
    }
    for key, pattern in patterns.items():
        m = re.search(pattern, text)
        if m:
            value: Any = m.group(1).strip()
            if key in {"voltage_v", "temperature_c"}:
                value = float(value)
            out[key] = value
    return out


def serials_from_list(text: str) -> list[str]:
    return sorted(set(re.findall(r"\[([A-Za-z0-9]+)\]\s+at port", text)))


def git_metadata() -> dict[str, Any]:
    guard()
    head = run(["git", "rev-parse", "HEAD"]).stdout.strip()
    guard()
    branch = run(["git", "branch", "--show-current"]).stdout.strip()
    guard()
    status = run(["git", "status", "--porcelain=v1"]).stdout.splitlines()
    return {"head": head, "branch": branch, "dirty": bool(status), "status": status}


def kv_fields(row: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for field in row.rstrip().split(",")[1:]:
        if "=" in field:
            key, value = field.split("=", 1)
            out[key] = value
    return out


def intv(kv: dict[str, str], key: str, default: int = 0) -> int:
    try:
        return int(kv.get(key, str(default)), 0)
    except ValueError:
        return default


def decimal_mbps(byte_count: int, ticks: int) -> float | None:
    if not ticks:
        return None
    return byte_count * TICKS_PER_SECOND / ticks / 1_000_000.0


def symbolize(extractor_stderr: str, elf: Path | None) -> str | None:
    m = re.search(r"\bepc=0x([0-9a-fA-F]{8})\b", extractor_stderr)
    if not m or not elf:
        return None
    n64_inst = Path(os.environ.get(
        "N64_INST", str(Path.home() / ".local/share/n64-toolchain")))
    addr2line = n64_inst / "bin" / "mips64-elf-addr2line"
    guard_repo_path(elf)
    if not elf.exists() or not addr2line.exists():
        return None
    guard_repo_path(elf)
    cp = run([
        str(addr2line), "-e", str(elf), "-f", "-C", "-i",
        f"0x{m.group(1)}",
    ], check=False)
    return (cp.stdout or cp.stderr).strip() or None


def build_summary(meta: dict[str, Any], rows: list[str],
                  extractor_stderr: str) -> str:
    schema = None
    statuses: list[tuple[str, str]] = []
    for row in rows:
        if row.startswith("META,") and schema is None:
            try:
                schema = int(kv_fields(row).get("schema", ""))
            except ValueError:
                pass
        parts = row.split(",")
        if len(parts) >= 3 and parts[0] == "STATUS":
            statuses.append((parts[1], parts[2]))

    before = meta["sc64_before"]
    after = meta["sc64_after"]
    lines = [
        "# Tensor64 physical SC64 capture",
        "",
        f"- Captured: `{meta['captured_at']}`",
        f"- Schema: `{schema if schema is not None else 'unknown'}`",
        f"- Telemetry payload: **{meta.get('telemetry_validation', 'unknown')}**",
        f"- SC64 serial: `{', '.join(meta['sc64_serials']) or 'unknown'}`",
        f"- Firmware: `{before.get('firmware', 'unknown')}`",
        f"- Git: `{meta['git']['head']}`" +
            (" (dirty working tree)" if meta["git"]["dirty"] else ""),
        f"- ROM SHA-256: `{meta.get('rom_sha256') or 'not supplied'}`",
        f"- Console revision: `{meta.get('console_revision') or 'not recorded'}`",
        f"- Expansion Pak: `{meta.get('expansion_pak') or 'not recorded'}`",
        f"- PI FIFO flags before / after: `{before.get('pi_fifo_flags','?')}` / "
            f"`{after.get('pi_fifo_flags','?')}`",
        f"- Cart voltage before / after: `{before.get('voltage_v','?')}` / "
            f"`{after.get('voltage_v','?')}` V",
        f"- Cart temperature before / after: `{before.get('temperature_c','?')}` / "
            f"`{after.get('temperature_c','?')}` °C",
        "",
        "## Completion",
        "",
    ]
    lines.extend(
        [f"- `{name}`: **{state}**" for name, state in statuses]
        or ["- No STATUS records were present."]
    )

    crash = next(
        (x for x in extractor_stderr.splitlines() if x.startswith("crash capsule:")),
        None)
    live = next(
        (x for x in extractor_stderr.splitlines() if x.startswith("live checkpoint:")),
        None)
    if crash:
        lines += ["", "## Crash capsule", "", f"`{crash}`"]
        if meta.get("crash_symbolization"):
            lines += ["", "Symbolized EPC:", "", "```text",
                      meta["crash_symbolization"], "```"]
    elif live:
        lines += ["", "## Last live checkpoint", "", f"`{live}`"]

    qualify = [x for x in rows if x.startswith("T64BENCH,PI_QUALIFY")]
    if qualify:
        lines += ["", "## Production PI qualification", ""]
        lines.extend(f"`{x}`" for x in qualify)

    size_rows = [x for x in rows if x.startswith("PI_RAW_SIZE,")]
    if size_rows:
        lines += [
            "", "## Quiet raw-PI calibration", "",
            "| bytes | conservative median upper-bound MB/s | SC64 median upper-bound MB/s | speedup | fast CRC failures | guard changes boot/fast |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for row in size_rows:
            kv = kv_fields(row)
            n = intv(kv, "bytes")
            bt = intv(kv, "boot_median_maxbound")
            ft = intv(kv, "fast_median_maxbound")
            br = decimal_mbps(n, bt)
            fr = decimal_mbps(n, ft)
            speed = fr / br if br and fr else None
            lines.append(
                f"| {n} | {br:.3f} | {fr:.3f} | {speed:.3f}× | "
                f"{intv(kv,'fast_crc_failures')} | "
                f"{intv(kv,'boot_guard_changes')}/{intv(kv,'fast_guard_changes')} |"
                if br is not None and fr is not None and speed is not None else
                f"| {n} | n/a | n/a | n/a | {intv(kv,'fast_crc_failures')} | "
                f"{intv(kv,'boot_guard_changes')}/{intv(kv,'fast_guard_changes')} |"
            )

    pattern_rows = [x for x in rows if x.startswith("PI_RAW_PATTERN,")]
    if pattern_rows:
        lines += [
            "", "### Access locality", "",
            "| pattern | bytes | requests | conservative wall ticks | SC64 wall ticks | data match |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for row in pattern_rows:
            kv = kv_fields(row)
            lines.append(
                f"| {kv.get('pattern','?')} | {intv(kv,'bytes')} | "
                f"{intv(kv,'requests')} | {intv(kv,'boot_wall')} | "
                f"{intv(kv,'fast_wall')} | {kv.get('match','?')} |"
            )

    if meta.get("notes"):
        lines += ["", "## Notes", "", meta["notes"]]
    return "\n".join(lines).rstrip() + "\n"


def cmd_build(args: argparse.Namespace) -> int:
    guard()
    n64_inst = Path(os.environ.get(
        "N64_INST", str(Path.home() / ".local/share/n64-toolchain")))
    if not (n64_inst / "bin" / "n64tool").exists():
        raise SystemExit(f"N64 toolchain not found at {n64_inst}")
    env = os.environ.copy()
    env["N64_INST"] = str(n64_inst)
    env["PATH"] = str(n64_inst / "bin") + os.pathsep + env.get("PATH", "")
    stamp = dt.datetime.now().strftime("%Y%m%d%H%M%S")
    build_dir = T64_WORK / "n64build" / f"n64build_tensor64_sc64_{args.kind}_{stamp}"

    if args.kind == "production":
        make_args = [
            "make", "-j4", f"BUILD_DIR={build_dir}",
            "MODEL_HARDWARE_TELEMETRY=1", "MODEL_FALCON_DECODER=1",
            "FALCON_STATUS_INDICATOR=1", "FALCON_STALL_DIAGNOSTICS=1",
            "FALCON_DEV_RELAUNCH=1", "FALCON_PI_QUALIFY=1",
            "FALCON_PIN_SLABS=0",
            "MODEL_WEIGHTS_FILE=../../data/falcon-h1-tiny-90m-g64.t64f",
            f"SMOL_MAX_NEW={args.tokens}", "SMOL_PROMPT=1", "SMOL_PROMPT_TRUNC=1",
            "SMOL_PI_LAT=5", "SMOL_PI_PWD=12", "SMOL_PI_PGS=15", "SMOL_PI_RLS=2",
            "FALCON_EXTRA=-DT64_FALCON_FINE_PROFILE=1",
        ]
        source = BENCH / "hardware_telemetry.z64"
        output = Path(args.output).expanduser() if args.output else             DIST / "Falcon-H1-SC64-Debug-Production.z64"
    else:
        make_args = [
            "make", "-j4", f"BUILD_DIR={build_dir}",
            "MODEL_HARDWARE_TELEMETRY=1", "MODEL_PI_CALIBRATION=1",
            f"PI_CALIBRATION_QUIET={0 if args.vi_active else 1}",
            f"PI_CALIBRATION_STRESS={args.stress}",
        ]
        source = BENCH / "pi_calibration.z64"
        output = Path(args.output).expanduser() if args.output else             DIST / "SC64-PI-Calibration-Quiet.z64"

    guard()
    cp = subprocess.run(make_args, cwd=BENCH, env=env)
    if cp.returncode:
        return cp.returncode
    guard()
    guard_repo_path(output.parent)
    output.parent.mkdir(parents=True, exist_ok=True)
    guard_repo_path(source)
    guard_repo_path(output)
    shutil.copy2(source, output)
    print(f"ROM={output}")
    print(f"SHA256={digest(output)}")
    print(f"ELF={build_dir / 'tensor64_bench.elf'}")
    return 0


def cmd_upload(args: argparse.Namespace) -> int:
    guard()
    rom = Path(args.rom).expanduser().resolve()
    if not rom.is_file():
        raise SystemExit(f"ROM not found: {rom}")
    require_rom_status(rom)
    if not DEPLOYER.exists():
        raise SystemExit(f"Missing {DEPLOYER}")

    port = require_sc64_port_free()
    smoke_proc = None
    smoke_log = None
    if not args.no_ares_smoke:
        label = "sc64-upload-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        guard()
        smoke_proc, smoke_log = start_ares_smoke(rom, label)
        print(f"ARES_SMOKE=started log={smoke_log}")

    argv = deployer_argv(port, "upload", "--save-type", "sram", "--no-shadow")
    if not args.bootloader:
        argv.append("--direct")
    if args.reboot:
        argv.append("--reboot")
    argv.append(str(rom))

    timed_out = False
    cp = None
    try:
        guard()
        cp = run(argv, check=False, timeout=args.upload_timeout)
        sys.stdout.write(cp.stdout)
        sys.stderr.write(cp.stderr)
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        print(
            f"SC64_UPLOAD=timeout after {args.upload_timeout:.1f}s; "
            "the deployer was terminated rather than left holding the port",
            file=sys.stderr,
        )
        if exc.stdout:
            sys.stdout.write(exc.stdout if isinstance(exc.stdout, str)
                             else exc.stdout.decode(errors="replace"))
        if exc.stderr:
            sys.stderr.write(exc.stderr if isinstance(exc.stderr, str)
                             else exc.stderr.decode(errors="replace"))

    smoke_ok = True
    if smoke_proc is not None and smoke_log is not None:
        evidence, verdict = finish_ares_smoke(
            smoke_proc, smoke_log, args.ares_timeout,
            require_complete=args.ares_complete,
        )
        smoke_ok = verdict == "complete" or (
            verdict == "startup" and not args.ares_complete
        )
        print(f"ARES_SMOKE={verdict} log={smoke_log}")

    if timed_out:
        return 124
    if cp is None or cp.returncode:
        return cp.returncode if cp is not None else 1

    # Upload success is not enough: a physical reset must deterministically boot
    # the staged image with telemetry SRAM enabled.
    guard()
    info_cp = run(deployer_argv(port, "info"), check=False, timeout=10.0)
    if info_cp.returncode:
        sys.stderr.write(info_cp.stderr)
        print("SC64_STAGE=failed; post-upload info unavailable", file=sys.stderr)
        return 4
    state = parse_info(info_cp.stdout)
    expected_boot = None if args.bootloader else "ROM (direct)"
    save_ok = state.get("save_type") == "SRAM 256k"
    boot_ok = expected_boot is None or state.get("boot_mode") == expected_boot
    print(
        f"SC64_STAGE={'ready' if save_ok and boot_ok else 'invalid'} "
        f"boot={state.get('boot_mode', '?')} save={state.get('save_type', '?')}"
    )
    if not (save_ok and boot_ok):
        return 4
    return 0 if smoke_ok else 3


def cmd_capture(args: argparse.Namespace) -> int:
    guard()
    if not DEPLOYER.exists():
        raise SystemExit(f"Missing {DEPLOYER}")
    port = require_sc64_port_free()
    stamp = dt.datetime.now().astimezone().strftime("%Y%m%d-%H%M%S%z")
    out = Path(args.output_dir).expanduser() if args.output_dir else CAPTURE_ROOT / stamp
    guard_repo_path(out)
    out.mkdir(parents=True, exist_ok=False)

    guard()
    list_cp = run([str(DEPLOYER), "list"])
    guard()
    before_cp = run(deployer_argv(port, "info"))
    save = out / "telemetry.sav"
    guard()
    run(deployer_argv(port, "download", "save", str(save)), timeout=15.0)

    telemetry = out / "telemetry.txt"
    guard()
    ex = run([
        sys.executable, str(EXTRACTOR), str(save), "--allow-partial",
        "-o", str(telemetry),
    ], check=False)
    save_size = save.stat().st_size if save.exists() else None
    save_validation = classify_raw_sram(save_size)
    validation = classify_extractor(ex.returncode, ex.stderr)
    guard_repo_path(telemetry)
    if not telemetry.exists():
        guard_repo_path(telemetry)
        telemetry.write_text("", encoding="utf-8")

    guard()
    after_cp = run(deployer_argv(port, "info"))
    git = git_metadata()
    rom = Path(args.rom).expanduser().resolve() if args.rom else None
    elf = Path(args.elf).expanduser().resolve() if args.elf else None
    if rom:
        guard_repo_path(rom)
    if elf:
        guard_repo_path(elf)
    rom_build_ids: set[str] = set()
    if rom and rom.exists():
        guard_repo_path(rom)
        rom_build_ids = rom_build_ids_from_bytes(rom.read_bytes())
    guard_repo_path(telemetry)
    telemetry_build_ids = rom_build_ids_from_telemetry(
        telemetry.read_text(encoding="utf-8", errors="replace")
    )
    rom_association = rom_telemetry_association(
        rom is not None,
        rom_build_ids=rom_build_ids,
        telemetry_build_ids=telemetry_build_ids,
    )
    meta: dict[str, Any] = {
        "captured_at": dt.datetime.now().astimezone().isoformat(),
        "git": git,
        "sc64_serials": serials_from_list(list_cp.stdout),
        "sc64_before": parse_info(before_cp.stdout),
        "sc64_after": parse_info(after_cp.stdout),
        "console_revision": args.console_revision,
        "expansion_pak": args.expansion_pak,
        "notes": args.notes,
        "save_sha256": digest(save) if save.exists() else None,
        "save_size": save_size,
        "save_expected_size": 32768,
        "save_validation": save_validation,
        "telemetry_sha256": digest(telemetry),
        "rom_path": str(rom) if rom else None,
        "rom_sha256": digest(rom) if rom and rom.exists() else None,
        "rom_telemetry_association": rom_association,
        "elf_path": str(elf) if elf else None,
        "extractor_stderr": ex.stderr,
        "telemetry_validation": validation,
    }
    meta["crash_symbolization"] = symbolize(ex.stderr, elf)

    for path, content in (
        (out / "sc64-list.txt", list_cp.stdout),
        (out / "sc64-info-before.txt", before_cp.stdout),
        (out / "sc64-info-after.txt", after_cp.stdout),
        (out / "extractor.txt", ex.stderr),
    ):
        guard_repo_path(path)
        path.write_text(content, encoding="utf-8")
    guard_repo_path(out / "capture.json")
    (out / "capture.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    guard_repo_path(telemetry)
    rows = telemetry.read_text(encoding="utf-8").splitlines()
    summary = build_summary(meta, rows, ex.stderr)
    guard_repo_path(out / "summary.md")
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(out)
    print(summary)
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    path = Path(args.capture_dir).expanduser()
    guard_repo_path(path / "capture.json")
    meta = json.loads((path / "capture.json").read_text(encoding="utf-8"))
    guard_repo_path(path / "telemetry.txt")
    rows = (path / "telemetry.txt").read_text(encoding="utf-8").splitlines()
    guard_repo_path(path / "extractor.txt")
    stderr = (path / "extractor.txt").read_text(encoding="utf-8")
    summary = build_summary(meta, rows, stderr)
    guard_repo_path(path / "summary.md")
    (path / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build")
    p.add_argument("kind", choices=["production", "calibration"])
    p.add_argument("--tokens", type=int, default=2)
    p.add_argument("--stress", type=int, choices=[0, 1, 2], default=0)
    p.add_argument("--vi-active", action="store_true")
    p.add_argument("--output")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("upload")
    p.add_argument("rom")
    p.add_argument("--reboot", action="store_true")
    p.add_argument("--bootloader", action="store_true",
                   help="stage through SC64 bootloader instead of deterministic direct boot")
    p.add_argument("--no-ares-smoke", action="store_true")
    p.add_argument("--ares-complete", action="store_true",
                   help="require an Ares semantic completion marker, not only startup")
    p.add_argument("--upload-timeout", type=float, default=45.0)
    p.add_argument("--ares-timeout", type=float, default=20.0)
    p.set_defaults(func=cmd_upload)

    p = sub.add_parser("capture")
    p.add_argument("--output-dir")
    p.add_argument("--rom")
    p.add_argument("--elf")
    p.add_argument("--console-revision")
    p.add_argument("--expansion-pak")
    p.add_argument("--notes")
    p.set_defaults(func=cmd_capture)

    p = sub.add_parser("analyze")
    p.add_argument("capture_dir")
    p.set_defaults(func=cmd_analyze)

    args = parser.parse_args()
    if args.command not in {"upload", "capture"}:
        return args.func(args)

    lock = None
    try:
        lock = acquire_sc64_lock(args.command)
        return args.func(args)
    except SC64LockError as exc:
        print(f"sc64_physical_harness: {exc}", file=sys.stderr)
        return 2
    finally:
        if lock is not None:
            release_sc64_lock(lock)


if __name__ == "__main__":
    raise SystemExit(main())

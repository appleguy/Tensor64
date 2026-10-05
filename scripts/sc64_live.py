#!/usr/bin/env python3
"""Tensor64 SummerCart64 live supervisor.

One process owns the SC64 at a time. The supervisor prefers libftdi on macOS,
starts Ares before physical uploads when requested, provides a passive UNF/USB
live log, and can capture/symbolize SRAM without leaving a stale debug process.

This tool deliberately does not poll SRAM during timed benchmarks. The watch
command downloads SRAM only when the ROM explicitly announces a recovery window.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import re
import select
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / "scripts" / "check_upstream_main_only.sh"
DIST = ROOT / "dist" / "summercart64_payload"
DEPLOYER = DIST / "host-tools" / "sc64deployer"
EXTRACTOR = ROOT / "benchmarks" / "n64" / "extract_hardware_telemetry.py"
LOCK = Path("/tmp/tensor64-sc64-supervisor.lock")
ARES = Path("/Applications/ares.app/Contents/MacOS/ares")
DEFAULT_CAPTURE_ROOT = Path("/tmp/tensor64-sc64-captures")


class SupervisorError(RuntimeError):
    pass


def guard() -> None:
    subprocess.run(["zsh", str(GUARD)], cwd=ROOT, check=True)


def repo_run(argv: list[str], *, check: bool = True,
             timeout: float | None = None,
             cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    guard()
    return subprocess.run(
        argv,
        cwd=cwd or ROOT,
        text=True,
        capture_output=True,
        check=check,
        timeout=timeout,
    )


def acquire_lock(action: str):
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    fp = LOCK.open("a+", encoding="utf-8")
    try:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        fp.seek(0)
        owner = fp.read().strip()
        raise SupervisorError(
            f"SC64 supervisor lock is held{': ' + owner if owner else ''}"
        ) from exc
    fp.seek(0)
    fp.truncate()
    fp.write(json.dumps({
        "pid": os.getpid(),
        "action": action,
        "started": dt.datetime.now().astimezone().isoformat(),
    }))
    fp.flush()
    return fp


def deployer_list() -> str:
    guard()
    if not DEPLOYER.exists():
        raise SupervisorError(f"missing deployer: {DEPLOYER}")
    cp = repo_run([str(DEPLOYER), "list"], timeout=8)
    return cp.stdout + cp.stderr


def discover_ports() -> tuple[list[str], list[str]]:
    text = deployer_list()
    ftdi = re.findall(r"at port \[(ftdi://[^\]]+)\]", text)
    serial = re.findall(r"at port \[(serial://[^\]]+)\]", text)
    serial.sort(key=lambda x: ("/cu." not in x, x))
    return list(dict.fromkeys(ftdi)), list(dict.fromkeys(serial))


def choose_port(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    ftdi, serial = discover_ports()
    if ftdi:
        return ftdi[0]
    if serial:
        return serial[0]
    raise SupervisorError("no SC64 port found")


def deployer_cmd(port: str, args: list[str], *, timeout: float = 30,
                 check: bool = False) -> subprocess.CompletedProcess[str]:
    return repo_run(
        [str(DEPLOYER), "-p", port, *args],
        check=check,
        timeout=timeout,
    )


def print_cp(cp: subprocess.CompletedProcess[str]) -> None:
    if cp.stdout:
        sys.stdout.write(cp.stdout)
    if cp.stderr:
        sys.stderr.write(cp.stderr)


def start_ares_smoke(rom: Path, label: str) -> tuple[subprocess.Popen[str], Path]:
    if not ARES.exists():
        raise SupervisorError(f"Ares not installed at {ARES}")
    guard()
    if not rom.is_file():
        raise SupervisorError(f"ROM not found: {rom}")

    run_dir = Path("/tmp/ares_runs") / label
    run_dir.mkdir(parents=True, exist_ok=True)
    staged = run_dir / f"{label}.z64"
    log = run_dir / f"{label}.log"
    shutil.copy2(rom, staged)
    log_fp = log.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            str(ARES),
            "--system", "Nintendo 64",
            "--no-file-prompt",
            "--setting", "Audio/Driver=None",
            "--setting", "Video/Driver=Metal",
            "--setting", "Video/Blocking=false",
            "--setting", "Video/ThreadedRenderer=true",
            "--setting", "Input/Defocus=Block",
            "--setting", "Nintendo64/ExpansionPak=true",
            staged.name,
        ],
        cwd=run_dir,
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    log_fp.close()
    return proc, log


def ares_smoke_state(proc: subprocess.Popen[str], log: Path) -> str:
    time.sleep(0.8)
    text = log.read_text(errors="replace") if log.exists() else ""
    if proc.poll() is not None:
        return f"exited rc={proc.returncode}"
    if "T64LIVE,BOOT" in text or "T64BENCH,SAVE_DMA_COMPLETE" in text:
        return "running; Tensor64 startup observed"
    if "Loaded " in text:
        return "running; ROM loaded"
    return "running; awaiting startup marker"


def capture(port: str, out_dir: Path, elf: Path | None = None) -> int:
    out_dir.mkdir(parents=True, exist_ok=False)
    save = out_dir / "telemetry.sav"

    before = deployer_cmd(port, ["info"], timeout=8)
    (out_dir / "sc64-info.txt").write_text(before.stdout + before.stderr)

    dl = deployer_cmd(port, ["download", "save", str(save)], timeout=8)
    (out_dir / "download.txt").write_text(dl.stdout + dl.stderr)
    if dl.returncode:
        print_cp(dl)
        return dl.returncode

    guard()
    ex = subprocess.run(
        [
            sys.executable,
            str(EXTRACTOR),
            str(save),
            "--allow-partial",
            "-o",
            str(out_dir / "telemetry.txt"),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    (out_dir / "extractor.stdout.txt").write_text(ex.stdout)
    (out_dir / "extractor.stderr.txt").write_text(ex.stderr)
    sys.stderr.write(ex.stderr)

    if elf and elf.exists():
        m = re.search(r"\bepc=0x([0-9a-fA-F]{8})\b", ex.stderr)
        if m:
            addr2line = Path(os.environ.get(
                "N64_INST",
                str(Path.home() / ".local/share/n64-toolchain"),
            )) / "bin" / "mips64-elf-addr2line"
            if addr2line.exists():
                sym = subprocess.run(
                    [
                        str(addr2line),
                        "-e", str(elf),
                        "-f", "-C", "-i",
                        f"0x{m.group(1)}",
                    ],
                    text=True,
                    capture_output=True,
                )
                (out_dir / "crash-symbolization.txt").write_text(
                    sym.stdout + sym.stderr
                )
                if sym.stdout:
                    print(sym.stdout, end="")

    print(out_dir)
    return ex.returncode


def debug_process(port: str) -> subprocess.Popen[str]:
    guard()
    return subprocess.Popen(
        [str(DEPLOYER), "-p", port, "debug", "--no-writeback"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
    )


def terminate_child(proc: subprocess.Popen[str] | None) -> None:
    if not proc or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2)


def cmd_status(args: argparse.Namespace) -> int:
    port = choose_port(args.port)
    cp = deployer_cmd(port, ["info"], timeout=8)
    print(f"port={port}")
    print_cp(cp)
    return cp.returncode


def cmd_upload(args: argparse.Namespace) -> int:
    rom = Path(args.rom).expanduser().resolve()
    guard()
    if not rom.is_file():
        raise SupervisorError(f"ROM not found: {rom}")

    port = choose_port(args.port)
    ares_proc = None
    ares_log = None
    if args.ares:
        label = args.label or (
            f"sc64-{rom.stem}-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
        )
        ares_proc, ares_log = start_ares_smoke(rom, label)
        print(f"ares_pid={ares_proc.pid}")
        print(f"ares_log={ares_log}")

    deploy_args = ["upload"]
    if args.reboot:
        deploy_args.append("--reboot")
    deploy_args += ["--save-type", "sram", "--no-shadow", str(rom)]
    cp = deployer_cmd(port, deploy_args, timeout=args.timeout)
    print_cp(cp)

    if ares_proc and ares_log:
        print(f"ares_smoke={ares_smoke_state(ares_proc, ares_log)}")
    return cp.returncode


def cmd_capture(args: argparse.Namespace) -> int:
    port = choose_port(args.port)
    stamp = dt.datetime.now().astimezone().strftime("%Y%m%d-%H%M%S%z")
    out = Path(args.output).expanduser() if args.output else (
        DEFAULT_CAPTURE_ROOT / f"{stamp}-{args.label}"
    )
    elf = Path(args.elf).expanduser().resolve() if args.elf else None
    if elf:
        guard()
    return capture(port, out, elf)


def cmd_debug(args: argparse.Namespace) -> int:
    port = choose_port(args.port)
    proc = debug_process(port)

    def stop(_signum=None, _frame=None):
        terminate_child(proc)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    started = time.monotonic()
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if args.seconds and time.monotonic() - started >= args.seconds:
                break
    finally:
        terminate_child(proc)
    return proc.returncode or 0


def cmd_watch(args: argparse.Namespace) -> int:
    """Stream USB log, auto-capture recovery SRAM, and reconnect after reboot."""
    port = choose_port(args.port)
    elf = Path(args.elf).expanduser().resolve() if args.elf else None
    if elf:
        guard()

    recovery_captures = 0
    started = time.monotonic()
    while True:
        if args.seconds and time.monotonic() - started >= args.seconds:
            return 0

        proc = debug_process(port)
        saw_recovery = False
        try:
            assert proc.stdout is not None
            while True:
                if args.seconds:
                    remaining = args.seconds - (time.monotonic() - started)
                    if remaining <= 0:
                        return 0
                    poll_timeout = min(0.25, remaining)
                else:
                    poll_timeout = 0.25

                readable, _, _ = select.select(
                    [proc.stdout.fileno()], [], [], poll_timeout
                )
                if not readable:
                    if proc.poll() is not None:
                        break
                    continue

                line = proc.stdout.readline()
                if not line:
                    if proc.poll() is not None:
                        break
                    continue

                sys.stdout.write(line)
                sys.stdout.flush()

                if "T64LIVE,RECOVERY_WAIT" not in line:
                    continue

                saw_recovery = True
                terminate_child(proc)

                stamp = dt.datetime.now().astimezone().strftime(
                    "%Y%m%d-%H%M%S%z"
                )
                out = DEFAULT_CAPTURE_ROOT / f"{stamp}-auto-recovery"
                rc = capture(port, out, elf)
                recovery_captures += 1
                print(
                    f"T64HOST,RECOVERY_CAPTURE,rc={rc},path={out},"
                    f"count={recovery_captures}"
                )
                sys.stdout.flush()

                if args.once:
                    return rc

                # The ROM holds evidence for 10 s from RECOVERY_WAIT, writes an
                # acknowledgement, then warm-relaunches.  Stay off the port
                # through that window so capture/reboot do not contend.
                time.sleep(11.0)
                break
        finally:
            terminate_child(proc)

        if saw_recovery:
            continue

        # A warm reboot or cable/backend transition can end debug normally.
        # Reconnect instead of leaving a stale process or silently stopping.
        if args.once:
            return proc.returncode or 0
        time.sleep(0.5)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--port",
        help="explicit sc64deployer port; default prefers libftdi",
    )
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("status")
    s.set_defaults(func=cmd_status)

    u = sub.add_parser("upload")
    u.add_argument("rom")
    u.add_argument(
        "--reboot",
        action="store_true",
        help="use SC64 Ping/Halt/upload/Reboot hot-reload flow",
    )
    u.add_argument(
        "--ares",
        action="store_true",
        help="start Ares smoke before beginning the physical upload",
    )
    u.add_argument("--label")
    u.add_argument("--timeout", type=float, default=30)
    u.set_defaults(func=cmd_upload)

    c = sub.add_parser("capture")
    c.add_argument("--output")
    c.add_argument("--label", default="manual")
    c.add_argument("--elf")
    c.set_defaults(func=cmd_capture)

    d = sub.add_parser("debug")
    d.add_argument("--seconds", type=float)
    d.set_defaults(func=cmd_debug)

    w = sub.add_parser("watch")
    w.add_argument("--elf")
    w.add_argument("--once", action="store_true",
                   help="stop after the first recovery capture or disconnect")
    w.add_argument("--seconds", type=float,
                   help="optional total supervisor runtime")
    w.set_defaults(func=cmd_watch)

    return p


def main() -> int:
    args = build_parser().parse_args()
    lock = None
    try:
        lock = acquire_lock(args.command)
        return args.func(args)
    except (
        SupervisorError,
        subprocess.TimeoutExpired,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"sc64_live: {exc}", file=sys.stderr)
        return 2
    finally:
        if lock is not None:
            try:
                # Clear diagnostics while still owning the inode.  Do not unlink:
                # removing a locked pathname can let a second process lock a new
                # inode and split ownership.
                lock.seek(0)
                lock.truncate()
                lock.flush()
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
                lock.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())

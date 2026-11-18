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
import array
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import termios
import time

from sc64_hold import require_console_hold
from sc64_lock import SC64LockError, acquire_sc64_lock, release_sc64_lock, require_rom_status, record_uploaded_rom, patch_workload_rom
import sc64_hold

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / "scripts" / "check_upstream_main_only.sh"
DIST = ROOT / "dist" / "summercart64_payload"
DEPLOYER = DIST / "host-tools" / "sc64deployer"
EXTRACTOR = ROOT / "benchmarks" / "n64" / "extract_hardware_telemetry.py"
ARES = Path("/Applications/ares.app/Contents/MacOS/ares")
DEFAULT_CAPTURE_ROOT = Path("/tmp/tensor64-sc64-captures")
DEFAULT_PHYSICAL_CAPTURE_ROOT = ROOT / "benchmarks" / "n64" / "results" / "physical-sc64"


class SupervisorError(RuntimeError):
    pass


AUX_PING = 0xFF000000
AUX_HALT = 0xFF000001
AUX_REBOOT = 0xFF000002
AUX_COUNT = 0xFF000003
AUX_PROGRESS_BASE = 0x5436F000
AUX_PROGRESS_MASK = 0xFFFFF000
AUX_PROGRESS_SEQ_MASK = 0x00000FFF
NOMINAL_COUNT_TICKS_PER_SECOND = 46_875_000.0
AUX_PROGRESS_DONE = 0x5436E001
AUX_PROGRESS_INCOMPLETE = 0x5436E002
AUX_NAMES = {
    AUX_PING: "PING",
    AUX_HALT: "HALT",
    AUX_REBOOT: "REBOOT",
    AUX_COUNT: "COUNT",
}


RECOVERY_ATTEMPTS = ("none", "warm-relaunch", "physical-reset", "power-cycle")


def aux_progress_sequence(value: int) -> int | None:
    if value & AUX_PROGRESS_MASK != AUX_PROGRESS_BASE:
        return None
    return value & AUX_PROGRESS_SEQ_MASK


def debug_progress_sequence(line: str) -> int | None:
    match = re.search(r"\bT64WATCH,HEARTBEAT,seq=(\d+)\b", line)
    return int(match.group(1)) if match else None


def recovery_recommendation(
    sc64_usb_alive: bool,
    n64_aux_alive: bool | None,
    last_attempt: str,
) -> tuple[str, str]:
    """Classify the least-destructive next recovery action."""
    if last_attempt not in RECOVERY_ATTEMPTS:
        raise ValueError(f"unknown recovery attempt {last_attempt!r}")

    if not sc64_usb_alive:
        if last_attempt == "power-cycle":
            return (
                "hardware-link-diagnostic-required",
                "SC64 USB/control plane is still unavailable after a power-cycle",
            )
        return (
            "check-usb-or-power-cycle",
            "SC64 USB/control plane is unavailable; distinguish host-link failure from cart/console power state",
        )

    if n64_aux_alive is None:
        return (
            "aux-diagnostic-required",
            "SC64 USB/control plane is alive but the N64 AUX path could not be tested",
        )

    if n64_aux_alive:
        return (
            "warm-relaunch-available",
            "SC64 USB and N64 AUX both respond; warm relaunch is the least-destructive recovery",
        )

    if last_attempt == "physical-reset":
        return (
            "power-cycle-required",
            "SC64 USB responds but N64 AUX is still dead after physical RESET",
        )
    if last_attempt == "power-cycle":
        return (
            "hardware-diagnostic-required",
            "N64 AUX is still dead after a full power-cycle; investigate SC64 SDRAM, power, contacts, or console state",
        )
    return (
        "physical-reset-required",
        "SC64 USB responds but N64 AUX does not; guest execution/control is not recoverable through AUX",
    )


class RawSC64Serial:
    """Minimal serial framing for SC64 AUX recovery/control probes."""

    def __init__(self, path: str, timeout: float):
        require_console_hold("RawSC64Serial")
        self.timeout = timeout
        self.fd = -1
        self._admission = sc64_hold.admission(timeout=0)
        self._admission.__enter__()
        try:
            self.fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            attrs = termios.tcgetattr(self.fd)
            attrs[0] = 0
            attrs[1] = 0
            attrs[2] = termios.CLOCAL | termios.CREAD | termios.CS8
            attrs[3] = 0
            attrs[4] = termios.B115200
            attrs[5] = termios.B115200
            attrs[6][termios.VMIN] = 0
            attrs[6][termios.VTIME] = 0
            termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
            self._rxbuf = bytearray()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        try:
            if self.fd >= 0:
                os.close(self.fd)
                self.fd = -1
        finally:
            if self._admission is not None:
                self._admission.__exit__(None, None, None)
                self._admission = None

    def __enter__(self) -> "RawSC64Serial":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _modem_bits(self) -> int:
        bits = array.array("i", [0])
        fcntl.ioctl(self.fd, termios.TIOCMGET, bits, True)
        return int(bits[0])

    def _set_dtr(self, enabled: bool) -> None:
        bits = array.array("i", [termios.TIOCM_DTR])
        req = termios.TIOCMBIS if enabled else termios.TIOCMBIC
        fcntl.ioctl(self.fd, req, bits, True)

    def resync(self, timeout: float = 2.0) -> None:
        deadline = time.monotonic() + timeout
        self._set_dtr(True)
        while not (self._modem_bits() & termios.TIOCM_DSR):
            if time.monotonic() >= deadline:
                raise SupervisorError("timed out waiting for SC64 DSR high")
            time.sleep(0.001)
        termios.tcflush(self.fd, termios.TCIOFLUSH)
        self._rxbuf.clear()
        self._set_dtr(False)
        while self._modem_bits() & termios.TIOCM_DSR:
            if time.monotonic() >= deadline:
                raise SupervisorError("timed out waiting for SC64 DSR low")
            time.sleep(0.001)

    def _write_all(self, data: bytes) -> None:
        view = memoryview(data)
        deadline = time.monotonic() + self.timeout
        while view:
            try:
                n = os.write(self.fd, view)
                view = view[n:]
            except BlockingIOError:
                pass
            if not view:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SupervisorError("SC64 serial write timed out")
            select.select([], [self.fd], [], remaining)

    def _read_into_buffer(self, deadline: float) -> None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        readable, _, _ = select.select([self.fd], [], [], remaining)
        if not readable:
            raise TimeoutError
        try:
            chunk = os.read(self.fd, 65536)
        except BlockingIOError:
            return
        if chunk:
            self._rxbuf.extend(chunk)

    def _frame(self, deadline: float) -> tuple[bytes, bytes, bytes]:
        valid_idents = (b"CMP", b"ERR", b"PKT")
        while True:
            starts = [
                pos
                for ident in valid_idents
                if (pos := self._rxbuf.find(ident)) >= 0
            ]
            if not starts:
                if len(self._rxbuf) > 2:
                    del self._rxbuf[:-2]
                self._read_into_buffer(deadline)
                continue

            start = min(starts)
            if start:
                del self._rxbuf[:start]

            if len(self._rxbuf) < 8:
                self._read_into_buffer(deadline)
                continue

            ident = bytes(self._rxbuf[:3])
            command = bytes(self._rxbuf[3:4])
            length = struct.unpack(">I", self._rxbuf[4:8])[0]
            if length > 64 * 1024 * 1024:
                del self._rxbuf[0]
                continue

            total = 8 + length
            if len(self._rxbuf) < total:
                self._read_into_buffer(deadline)
                continue

            body = bytes(self._rxbuf[8:total])
            del self._rxbuf[:total]
            return ident, command, body

    def next_aux_packet(self, timeout: float) -> int | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                ident, command, body = self._frame(deadline)
            except TimeoutError:
                return None
            if ident == b"PKT" and command == b"X" and len(body) >= 4:
                return struct.unpack(">I", body[:4])[0]
        return None

    def aux(self, value: int, *, require_echo: bool = True) -> dict[str, object]:
        termios.tcflush(self.fd, termios.TCIFLUSH)
        self._rxbuf.clear()
        started_ns = time.monotonic_ns()
        started = time.monotonic()
        self._write_all(b"CMDX" + struct.pack(">II", value, 0))
        deadline = started + self.timeout
        complete = False
        echo: int | None = None
        frames: list[str] = []
        while time.monotonic() < deadline:
            try:
                ident, command, body = self._frame(deadline)
            except TimeoutError:
                break
            frames.append(
                f"{ident.decode('ascii', 'replace')}/"
                f"{command.decode('ascii', 'replace')}:{len(body)}"
            )
            if ident == b"ERR" and command == b"X":
                raise SupervisorError(f"SC64 rejected AUX_WRITE: {body.hex()}")
            if ident == b"CMP" and command == b"X":
                complete = True
                continue
            if ident == b"PKT" and command == b"X" and len(body) >= 4:
                echo = struct.unpack(">I", body[:4])[0]
                if complete and (not require_echo or echo == value):
                    break
        ended_ns = time.monotonic_ns()
        return {
            "command_complete": complete,
            "echo": echo,
            "elapsed_ms": (ended_ns - started_ns) / 1_000_000.0,
            "host_start_ns": started_ns,
            "host_end_ns": ended_ns,
            "frames": frames,
        }


def _unwrap_u32_counts(values: list[int]) -> list[int]:
    if not values:
        return []
    out = [values[0] & 0xFFFFFFFF]
    wraps = 0
    previous = values[0] & 0xFFFFFFFF
    for value in values[1:]:
        current = value & 0xFFFFFFFF
        if current < previous:
            if previous - current <= 0x80000000:
                raise SupervisorError(
                    "CP0 Count moved backward without a plausible 32-bit wrap"
                )
            wraps += 1
        unwrapped = current + wraps * (1 << 32)
        if unwrapped <= out[-1]:
            raise SupervisorError("CP0 Count samples are not strictly increasing")
        out.append(unwrapped)
        previous = current
    return out


def fit_count_calibration(samples: list[dict[str, int]]) -> dict[str, object]:
    if len(samples) < 3:
        raise SupervisorError("Count calibration requires at least three samples")
    mids = [
        (int(s["host_start_ns"]) + int(s["host_end_ns"])) // 2
        for s in samples
    ]
    rtts = [
        int(s["host_end_ns"]) - int(s["host_start_ns"])
        for s in samples
    ]
    if any(rtt <= 0 for rtt in rtts):
        raise SupervisorError("Count calibration contains a non-positive AUX RTT")
    counts = _unwrap_u32_counts([int(s["count"]) for s in samples])
    x0 = mids[0]
    xs = [(mid - x0) / 1_000_000_000.0 for mid in mids]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(counts) / len(counts)
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom <= 0.0:
        raise SupervisorError("Count calibration host timestamps have no span")
    slope = sum(
        (x - mean_x) * (y - mean_y)
        for x, y in zip(xs, counts)
    ) / denom
    intercept = mean_y - slope * mean_x
    residuals = [
        y - (intercept + slope * x)
        for x, y in zip(xs, counts)
    ]

    host_span_ns = mids[-1] - mids[0]
    endpoint_uncertainty_ns = (rtts[0] + rtts[-1]) // 2
    min_span_ns = host_span_ns - endpoint_uncertainty_ns
    max_span_ns = host_span_ns + endpoint_uncertainty_ns
    if min_span_ns <= 0:
        raise SupervisorError("Count calibration interval is too short for AUX RTT")
    count_delta = counts[-1] - counts[0]
    lower = count_delta * 1_000_000_000.0 / max_span_ns
    upper = count_delta * 1_000_000_000.0 / min_span_ns
    max_residual = max(abs(v) for v in residuals)
    nominal_ppm = (
        (slope / NOMINAL_COUNT_TICKS_PER_SECOND) - 1.0
    ) * 1_000_000.0
    uncertainty_ppm = (
        (upper - lower) / slope * 1_000_000.0
        if slope > 0.0 else float("inf")
    )
    residual_fraction_ppm = (
        max_residual / count_delta * 1_000_000.0
        if count_delta > 0 else float("inf")
    )
    quality_reasons = []
    if host_span_ns < 5_000_000_000:
        quality_reasons.append("host_span_under_5s")
    if max(rtts) > 50_000_000:
        quality_reasons.append("aux_rtt_over_50ms")
    if uncertainty_ppm > 5_000.0:
        quality_reasons.append("endpoint_uncertainty_over_5000ppm")
    if residual_fraction_ppm > 1_000.0:
        quality_reasons.append("fit_residual_over_1000ppm_of_count_span")
    return {
        "ticks_per_second_estimate": slope,
        "ticks_per_second_lower_bound": lower,
        "ticks_per_second_upper_bound": upper,
        "nominal_ticks_per_second": NOMINAL_COUNT_TICKS_PER_SECOND,
        "estimate_ppm_from_nominal": nominal_ppm,
        "uncertainty_width_ppm": uncertainty_ppm,
        "max_fit_residual_fraction_ppm": residual_fraction_ppm,
        "accepted_for_seconds_conversion": not quality_reasons,
        "quality_reasons": quality_reasons,
        "host_span_ns": host_span_ns,
        "endpoint_uncertainty_ns": endpoint_uncertainty_ns,
        "max_aux_rtt_ns": max(rtts),
        "mean_aux_rtt_ns": sum(rtts) / len(rtts),
        "max_fit_residual_ticks": max_residual,
        "unwrapped_count_delta": count_delta,
        "unwrapped_counts": counts,
        "host_midpoint_ns": mids,
        "aux_rtt_ns": rtts,
    }


def count_calibration_identity_from_telemetry(path: str | Path) -> dict[str, object]:
    telemetry_path = Path(path)
    text = telemetry_path.read_text(encoding="utf-8")
    runtime: dict[str, str] | None = None
    schema19 = False
    ready = False
    done = False
    for line in text.splitlines():
        fields = line.strip().split(",")
        if not fields:
            continue
        attrs = {}
        positional = []
        for field in fields[1:]:
            if "=" in field:
                key, value = field.split("=", 1)
                attrs[key] = value
            else:
                positional.append(field)
        if fields[0] == "META" and attrs.get("hardware_profile_capture") == "runtime_registers_v2":
            if runtime is not None and attrs != runtime:
                raise SupervisorError("identity telemetry has conflicting runtime profile rows")
            runtime = attrs
        elif fields[0] == "META" and attrs.get("schema") == "19":
            if attrs.get("kind") != "count_calibration_control":
                raise SupervisorError("identity telemetry schema 19 has the wrong kind")
            schema19 = True
        elif fields[0] == "STATUS" and positional[:2] == ["count_calibration_control", "ready"]:
            ready = True
        elif fields[0] == "T64BENCH" and positional[:2] == ["COUNT_CALIBRATION_CONTROL_DONE", "1"]:
            done = True
    if not schema19 or not ready or not done:
        raise SupervisorError(
            "identity telemetry is not a complete schema-19 Count calibration control payload"
        )
    if runtime is None:
        raise SupervisorError("identity telemetry lacks runtime_registers_v2")
    required = {
        "dom1_lat", "dom1_pwd", "dom1_pgs", "dom1_rls",
        "ri_mode", "ri_config", "ri_select", "ri_refresh", "ri_latency",
        "cp0_prid", "cp1_fcr0", "count_clock_domain",
        "count_rate_source", "count_nominal_ticks_per_second",
        "count_calibration_id",
    }
    missing = sorted(required - set(runtime))
    if missing:
        raise SupervisorError(
            f"identity telemetry lacks runtime profile fields: {missing}"
        )
    if runtime["count_clock_domain"] != "cp0_count":
        raise SupervisorError("identity telemetry has the wrong Count clock domain")
    if runtime["count_rate_source"] != "nominal_unverified":
        raise SupervisorError(
            "schema-19 identity must begin from nominal_unverified Count provenance"
        )
    if runtime["count_calibration_id"] != "none":
        raise SupervisorError(
            "schema-19 identity must begin with count_calibration_id=none"
        )
    try:
        identity = {
            "cp0_prid": int(runtime["cp0_prid"], 0),
            "cp1_fcr0": int(runtime["cp1_fcr0"], 0),
            "pi_registers": {
                "lat": int(runtime["dom1_lat"], 0),
                "pwd": int(runtime["dom1_pwd"], 0),
                "pgs": int(runtime["dom1_pgs"], 0),
                "rls": int(runtime["dom1_rls"], 0),
            },
            "rdram_registers": {
                "mode": int(runtime["ri_mode"], 0),
                "config": int(runtime["ri_config"], 0),
                "select": int(runtime["ri_select"], 0),
                "refresh": int(runtime["ri_refresh"], 0),
                "latency": int(runtime["ri_latency"], 0),
            },
            "nominal_ticks_per_second": int(
                runtime["count_nominal_ticks_per_second"], 0
            ),
            "identity_telemetry_sha256": hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest(),
        }
    except ValueError as exc:
        raise SupervisorError(
            "identity telemetry contains an invalid numeric runtime field"
        ) from exc
    return identity


def count_calibration_artifact(
    samples: list[dict[str, int]], *, serial_device: str,
    hardware_identity: dict[str, object] | None = None,
) -> dict[str, object]:
    fit = fit_count_calibration(samples)
    artifact: dict[str, object] = {
        "schema": "tensor64.count_calibration.v1",
        "method": "sc64_aux_host_monotonic_midpoint",
        "guest_clock": "cp0_count",
        "host_clock": "python_time_monotonic_ns",
        "serial_device": serial_device,
        "sample_count": len(samples),
        "hardware_identity": hardware_identity,
        "measurement_safety": {
            "timed_benchmark_safe": False,
            "reason": (
                "Tensor64 AUX interrupt recovery aborts/resets in-flight PI; "
                "calibrate only while the guest is intentionally idle"
            ),
        },
        "fit": {
            key: value
            for key, value in fit.items()
            if key not in {"unwrapped_counts", "host_midpoint_ns", "aux_rtt_ns"}
        },
        "samples": [
            {
                "index": i,
                "count_u32": int(sample["count"]) & 0xFFFFFFFF,
                "count_unwrapped": fit["unwrapped_counts"][i],
                "host_start_ns": int(sample["host_start_ns"]),
                "host_end_ns": int(sample["host_end_ns"]),
                "host_midpoint_ns": fit["host_midpoint_ns"][i],
                "aux_rtt_ns": fit["aux_rtt_ns"][i],
            }
            for i, sample in enumerate(samples)
        ],
    }
    id_material = {
        key: value for key, value in artifact.items()
        if key != "serial_device"
    }
    canonical = json.dumps(
        id_material, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()[:24]
    artifact["count_calibration_id"] = f"t64:count_calibration:v1:{digest}"
    return artifact


# Pin at session start (owner selector 2026-10-22): the full repo guard runs once per process; helper scripts then
# run from byte copies taken at that moment, and pin_record() goes into the capture. Later commits or edits elsewhere
# in the checkout can neither change a running session's code nor discard it. Multi-session processes call repin().
PIN_HELPERS = (EXTRACTOR,)
_PIN: dict[str, object] | None = None


def _repo_modules() -> dict[str, str]:
    out = {}
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if not f or not f.endswith(".py"):
            continue
        try:
            out[str(Path(f).resolve().relative_to(ROOT))] = mod.__name__
        except ValueError:
            pass
    return out


def guard() -> None:
    global _PIN
    if _PIN is not None:
        return
    cp = subprocess.run(["zsh", str(GUARD)], cwd=ROOT, check=False, text=True, capture_output=True)
    guard_out = (cp.stdout + cp.stderr).strip()
    status_line = guard_out.replace("\n", "; ")
    print(f"guard status (rc={cp.returncode}): {status_line}", file=sys.stderr, flush=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, text=True, capture_output=True).stdout.strip()
    _PIN = {"commit": head, "guard": guard_out,
            "pinned_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "modules_at_pin": sorted(_repo_modules()),
            "helpers": {str(h.relative_to(ROOT)): h.read_bytes() for h in PIN_HELPERS}}


def repin() -> None:
    """Drop the pin so the next guard() re-checks the repo (call at each new session in a long-lived process)."""
    global _PIN
    _PIN = None


def pinned_helper(path: Path, out_dir: Path) -> Path:
    """Write the session-start copy of a helper into the capture and return its path."""
    guard()
    data = _PIN["helpers"][str(path.relative_to(ROOT))]
    copy = out_dir / "pinned" / path.name
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_bytes(data)
    return copy


def pin_record() -> dict[str, object]:
    """Provenance: pinned commit, helper hashes, and each loaded repo module vs its blob at that commit."""
    guard()
    commit = _PIN["commit"]
    modules = {}
    for rel in sorted(_repo_modules()):  # imported before the clean-tree guard = the pinned bytes by construction
        after = rel not in _PIN["modules_at_pin"]
        same = not after or (
            subprocess.run(["git", "ls-files", "--error-unmatch", "--", rel], cwd=ROOT, capture_output=True).returncode == 0
            and subprocess.run(["git", "diff", "--quiet", commit, "--", rel], cwd=ROOT).returncode == 0)
        modules[rel] = {"matches_pinned_commit": same, "loaded_after_pin": after}
    return {"schema": "tensor64-sc64-pin-v1", "commit": commit, "guard": _PIN["guard"], "pinned_utc": _PIN["pinned_utc"],
            "helpers_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in _PIN["helpers"].items()},
            "modules": modules, "all_modules_match": all(v["matches_pinned_commit"] for v in modules.values())}


def guard_repo_path(path: Path) -> None:
    try:
        path.expanduser().resolve().relative_to(ROOT)
    except ValueError:
        return
    guard()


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


def deployer_list() -> str:
    with sc64_hold.admission(timeout=0):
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


def choose_serial_device(explicit: str | None = None) -> str:
    if explicit:
        uri = explicit
    else:
        _, serial = discover_ports()
        if not serial:
            raise SupervisorError("no SC64 serial backend found")
        uri = serial[0]
    if not uri.startswith("serial://"):
        raise SupervisorError("AUX probe requires serial:// backend")
    return uri.removeprefix("serial://")


def deployer_cmd(port: str, args: list[str], *, timeout: float = 30,
                 check: bool = False) -> subprocess.CompletedProcess[str]:
    with sc64_hold.admission(timeout=0):
        return _deployer_cmd_admitted(port, args, timeout=timeout, check=check)


def _deployer_cmd_admitted(port: str, args: list[str], *, timeout: float,
                           check: bool) -> subprocess.CompletedProcess[str]:
    clean_path = None
    if args and args[0] == "upload":
        orig_rom = Path(args[-1])
        require_rom_status(orig_rom)
        patched_rom = patch_workload_rom(orig_rom)
        if patched_rom != orig_rom:
            clean_path = patched_rom
            args = list(args)
            args[-1] = str(patched_rom)
    try:
        cp = repo_run(
            [str(DEPLOYER), "-p", port, *args],
            check=check,
            timeout=timeout,
        )
        if args and args[0] == "upload" and cp.returncode == 0:
            # Record the source ROM, not the deleted stamped temp copy.
            record_uploaded_rom(orig_rom if clean_path else Path(args[-1]))
        return cp
    finally:
        if clean_path and clean_path.exists():
            try:
                clean_path.unlink()
            except OSError:
                pass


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


ARES_TERMINAL_MARKERS = (
    "T64BENCH,SAVE_DMA_COMPLETE,DONE",
    "T64BENCH,SAVE_DMA_COMPLETE,INCOMPLETE_TRUNCATED",
    "T64BENCH,SMOL_RUN_DONE",
    "T64BENCH,SMOL_ERROR",
    "T64BENCH,PI_CALIBRATION_DONE,1",
    "T64BENCH,CRASH_SELFTEST,capsule_saved=1",
)


def finish_ares_smoke(
    proc: subprocess.Popen[str], log: Path, timeout: float
) -> str:
    """Wait for a smoke terminal marker, then always reap the Ares child."""
    deadline = time.monotonic() + timeout
    reason = "timeout"
    try:
        while time.monotonic() < deadline:
            text = log.read_text(errors="replace") if log.exists() else ""
            marker = next((m for m in ARES_TERMINAL_MARKERS if m in text), None)
            if marker:
                reason = f"complete marker={marker}"
                break
            rc = proc.poll()
            if rc is not None:
                reason = f"exited rc={rc}"
                break
            time.sleep(0.5)
    finally:
        terminate_ares(proc)
    return reason


def capture(port: str, out_dir: Path, elf: Path | None = None) -> int:
    guard_repo_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    save = out_dir / "telemetry.sav"

    before = deployer_cmd(port, ["info"], timeout=8)
    guard_repo_path(out_dir / "sc64-info.txt")
    (out_dir / "sc64-info.txt").write_text(before.stdout + before.stderr)

    dl = deployer_cmd(port, ["download", "save", str(save)], timeout=8)
    guard_repo_path(out_dir / "download.txt")
    (out_dir / "download.txt").write_text(dl.stdout + dl.stderr)
    if dl.returncode:
        print_cp(dl)
        return dl.returncode

    guard()
    ex = subprocess.run(
        [
            sys.executable,
            str(pinned_helper(EXTRACTOR, out_dir)),
            str(save),
            "--allow-partial",
            "-o",
            str(out_dir / "telemetry.txt"),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    guard_repo_path(out_dir / "extractor.stdout.txt")
    (out_dir / "extractor.stdout.txt").write_text(ex.stdout)
    guard_repo_path(out_dir / "extractor.stderr.txt")
    (out_dir / "extractor.stderr.txt").write_text(ex.stderr)
    sys.stderr.write(ex.stderr)

    if elf:
        guard_repo_path(elf)
    if elf and elf.exists():
        m = re.search(r"\bepc=0x([0-9a-fA-F]{8})\b", ex.stderr)
        if m:
            addr2line = Path(os.environ.get(
                "N64_INST",
                str(Path.home() / ".local/share/n64-toolchain"),
            )) / "bin" / "mips64-elf-addr2line"
            if addr2line.exists():
                guard_repo_path(elf)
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
                guard_repo_path(out_dir / "crash-symbolization.txt")
                (out_dir / "crash-symbolization.txt").write_text(
                    sym.stdout + sym.stderr
                )
                if sym.stdout:
                    print(sym.stdout, end="")

    print(
        "telemetry_payload=" + (
            "validated" if ex.returncode == 0 else
            "salvage-only" if ex.returncode == 3 else
            f"invalid (extractor exit {ex.returncode})"
        )
    )
    print(out_dir)
    return 0


def debug_process(port: str, *, cwd: Path | None = None) -> subprocess.Popen[str]:
    guard()
    return subprocess.Popen(
        [str(DEPLOYER), "-p", port, "debug", "--no-writeback"],
        cwd=cwd or ROOT,
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
    )


def debug_process_bytes(port: str, *, cwd: Path | None = None) -> subprocess.Popen[bytes]:
    """Start the SC64 debug listener without text decoding or newline translation."""
    guard()
    return subprocess.Popen(
        [str(DEPLOYER), "-p", port, "debug", "--no-writeback"],
        cwd=cwd or ROOT,
        text=False,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
    )


def terminate_child(proc: subprocess.Popen[str] | subprocess.Popen[bytes] | None) -> None:
    if not proc or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2)


def terminate_ares(proc: subprocess.Popen[str] | None) -> None:
    """Terminate and reap the full Ares process group started by this supervisor."""
    if not proc or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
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

    try:
        deploy_args = ["upload"]
        if args.reboot:
            deploy_args.append("--reboot")
        deploy_args += ["--save-type", "sram", "--no-shadow", str(rom)]
        cp = deployer_cmd(port, deploy_args, timeout=args.timeout)
        print_cp(cp)

        if ares_proc and ares_log:
            print(f"ares_smoke={ares_smoke_state(ares_proc, ares_log)}")
            reason = finish_ares_smoke(ares_proc, ares_log, args.ares_timeout)
            print(f"ares_cleanup={reason}; process_reaped=1")
        return cp.returncode
    finally:
        # A deployer timeout/error must never leave the Ares preflight running.
        terminate_ares(ares_proc)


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
    expired = False
    try:
        assert proc.stdout is not None
        while True:
            if args.seconds:
                remaining = args.seconds - (time.monotonic() - started)
                if remaining <= 0:
                    expired = True
                    break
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
    finally:
        terminate_child(proc)
    return 0 if expired else (proc.returncode or 0)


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


def cmd_count_calibrate(args: argparse.Namespace) -> int:
    if not args.allow_pi_abort:
        raise SupervisorError(
            "Count calibration uses AUX interrupts that can abort/reset an "
            "in-flight PI DMA; run only while the guest is intentionally idle "
            "and pass --allow-pi-abort"
        )
    if args.samples < 3:
        raise SupervisorError("--samples must be at least 3")
    if args.duration < 1.0:
        raise SupervisorError("--duration must be at least 1 second")
    device = choose_serial_device(args.serial)
    interval = args.duration / (args.samples - 1)
    if interval > 30.0:
        raise SupervisorError(
            "Count calibration sample interval must be <=30 seconds so a "
            "32-bit wrap cannot be skipped"
        )
    samples: list[dict[str, int]] = []
    with RawSC64Serial(device, args.timeout) as link:
        if not args.no_resync:
            link.resync()
        start = time.monotonic()
        for index in range(args.samples):
            target = start + interval * index
            remaining = target - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            result = link.aux(AUX_COUNT, require_echo=False)
            if not result["command_complete"] or result["echo"] is None:
                raise SupervisorError(
                    f"AUX COUNT sample {index} did not return a guest Count value"
                )
            samples.append({
                "count": int(result["echo"]),
                "host_start_ns": int(result["host_start_ns"]),
                "host_end_ns": int(result["host_end_ns"]),
            })
            print(
                f"sample={index} count=0x{int(result['echo']):08x} "
                f"rtt_ms={float(result['elapsed_ms']):.3f}"
            )
    identity = count_calibration_identity_from_telemetry(
        args.identity_telemetry
    )
    artifact = count_calibration_artifact(
        samples,
        serial_device=device,
        hardware_identity=identity,
    )
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    fit = artifact["fit"]
    print(f"count_calibration_id={artifact['count_calibration_id']}")
    print(
        "ticks_per_second_estimate="
        f"{float(fit['ticks_per_second_estimate']):.6f}"
    )
    print(
        "ticks_per_second_bounds="
        f"{float(fit['ticks_per_second_lower_bound']):.6f},"
        f"{float(fit['ticks_per_second_upper_bound']):.6f}"
    )
    print(
        "estimate_ppm_from_nominal="
        f"{float(fit['estimate_ppm_from_nominal']):.3f}"
    )
    print(
        "calibration_quality="
        f"{'accepted' if fit['accepted_for_seconds_conversion'] else 'rejected'}"
    )
    if fit["quality_reasons"]:
        print("quality_reasons=" + ",".join(fit["quality_reasons"]))
    print(f"output={output}")
    return 0


def cmd_aux(args: argparse.Namespace) -> int:
    if not args.allow_pi_abort:
        raise SupervisorError(
            "AUX control can abort an in-flight PI DMA in Tensor64 rescue ROMs; "
            "re-run with --allow-pi-abort only outside timed measurements"
        )
    device = choose_serial_device(args.serial)
    value = {
        "ping": AUX_PING,
        "halt": AUX_HALT,
        "reboot": AUX_REBOOT,
    }[args.aux_command]
    print("measurement_safe=no")
    print("pi_abort_possible=yes")
    if args.aux_command in {"halt", "reboot"}:
        print(f"warning={args.aux_command} changes N64 execution state")
    print(f"serial_device={device}")
    with RawSC64Serial(device, args.timeout) as link:
        if not args.no_resync:
            link.resync()
        result = link.aux(value)
    complete = bool(result["command_complete"])
    echo = result["echo"]
    print(f"sc64_usb={'alive' if complete else 'no-command-completion'}")
    if echo is None:
        print("n64_aux=no-echo")
    else:
        print(f"n64_aux={'alive' if echo == value else 'unexpected-echo'}")
        print(f"aux_echo=0x{int(echo):08x}")
    print(f"aux_command={AUX_NAMES[value]}")
    print(f"elapsed_ms={float(result['elapsed_ms']):.1f}")
    if result["frames"]:
        print("frames=" + ",".join(str(x) for x in result["frames"]))
    return 0 if complete and echo == value else 2


def cmd_diagnose(args: argparse.Namespace) -> int:
    """Probe SC64 USB + guest AUX and emit an explicit recovery escalation."""
    if not args.allow_pi_abort:
        raise SupervisorError(
            "diagnose sends AUX PING, which can abort an in-flight PI DMA in "
            "Tensor64 rescue ROMs; re-run with --allow-pi-abort only outside "
            "timed measurements"
        )

    port = choose_port(args.port)
    info = deployer_cmd(port, ["info"], timeout=args.timeout)
    sc64_usb_alive = info.returncode == 0
    print(f"port={port}")
    print(f"last_recovery={args.last_recovery}")
    print(f"sc64_usb={'alive' if sc64_usb_alive else 'unavailable'}")

    aux_alive: bool | None = None
    if sc64_usb_alive:
        try:
            device = choose_serial_device(args.serial)
            print(f"serial_device={device}")
            with RawSC64Serial(device, args.timeout) as link:
                if not args.no_resync:
                    link.resync()
                result = link.aux(AUX_PING)
            complete = bool(result["command_complete"])
            echo = result["echo"]
            aux_alive = bool(complete and echo == AUX_PING)
            print(
                "n64_aux="
                + ("alive" if aux_alive else "no-echo-or-unexpected-response")
            )
            print(f"aux_command_complete={int(complete)}")
            if echo is not None:
                print(f"aux_echo=0x{int(echo):08x}")
            print(f"elapsed_ms={float(result['elapsed_ms']):.1f}")
        except (OSError, SupervisorError) as exc:
            print("n64_aux=untested")
            print(f"aux_error={exc}")

    action, reason = recovery_recommendation(
        sc64_usb_alive, aux_alive, args.last_recovery
    )
    print(f"next_action={action}")
    print(f"reason={reason}")
    print("measurement_safe=no")
    return 0


def cmd_watchdog(args: argparse.Namespace) -> int:
    """Passively renew a lease from the SC64 debug stream and recover stalls."""
    if args.timeout <= 0:
        raise SupervisorError("--timeout must be positive")
    if args.max_reboots < 0:
        raise SupervisorError("--max-reboots must be non-negative")

    port = choose_port(args.port)
    serial_device = choose_serial_device(args.serial)
    elf = Path(args.elf).expanduser().resolve() if args.elf else None
    if elf:
        guard_repo_path(elf)
    output_root = Path(args.output_root).expanduser().resolve()
    guard_repo_path(output_root)

    reboot_count = 0
    cycle = 0
    reboot_first = bool(args.reboot_first)

    while True:
        cycle += 1
        if reboot_first:
            with RawSC64Serial(serial_device, max(2.0, args.recovery_timeout)) as link:
                if not args.no_resync:
                    link.resync()
                result = link.aux(AUX_REBOOT)
            acknowledged = bool(
                result["command_complete"] and result["echo"] == AUX_REBOOT
            )
            print(
                "T64HOST,WATCHDOG_INITIAL_REBOOT,"
                f"ack={int(acknowledged)},elapsed_ms={float(result['elapsed_ms']):.1f}"
            )
            sys.stdout.flush()
            if not acknowledged:
                print("T64HOST,WATCHDOG_ESCALATE,physical_reset_required=1")
                return 4
            reboot_first = False
            time.sleep(args.reboot_grace)

        last_progress = time.monotonic()
        last_sequence: int | None = None
        heartbeat_count = 0
        proc = debug_process(port)

        print(
            f"T64HOST,WATCHDOG_ARMED,cycle={cycle},timeout_s={args.timeout:.3f},"
            f"reboots={reboot_count}/{args.max_reboots},transport=debug,"
            f"serial={serial_device}"
        )
        sys.stdout.flush()

        try:
            assert proc.stdout is not None
            while True:
                age = time.monotonic() - last_progress
                remaining = args.timeout - age
                if remaining <= 0:
                    break

                readable, _, _ = select.select(
                    [proc.stdout.fileno()], [], [], min(0.5, remaining)
                )
                if not readable:
                    if proc.poll() is not None:
                        # A debugger disconnect is not progress, but reconnecting
                        # is safe and avoids turning a transient host-side EOF into
                        # an immediate benchmark failure.
                        terminate_child(proc)
                        proc = debug_process(port)
                        assert proc.stdout is not None
                    continue

                line = proc.stdout.readline()
                if not line:
                    if proc.poll() is not None:
                        terminate_child(proc)
                        proc = debug_process(port)
                        assert proc.stdout is not None
                    continue

                sys.stdout.write(line)
                sys.stdout.flush()

                if "T64BENCH,SAVE_DMA_COMPLETE,DONE" in line:
                    print(
                        f"T64HOST,WATCHDOG_DONE,cycle={cycle},"
                        f"heartbeats={heartbeat_count}"
                    )
                    sys.stdout.flush()
                    return 0
                if "T64BENCH,SAVE_DMA_COMPLETE,INCOMPLETE_TRUNCATED" in line:
                    print(
                        f"T64HOST,WATCHDOG_INCOMPLETE,cycle={cycle},"
                        f"heartbeats={heartbeat_count}"
                    )
                    sys.stdout.flush()
                    return 2

                sequence = debug_progress_sequence(line)
                if sequence is None:
                    continue
                last_sequence = sequence
                heartbeat_count += 1
                last_progress = time.monotonic()
                print(
                    "T64HOST,WATCHDOG_HEARTBEAT,"
                    f"cycle={cycle},seq={sequence},count={heartbeat_count}"
                )
                sys.stdout.flush()
        finally:
            terminate_child(proc)

        timeout_age = time.monotonic() - last_progress
        stamp = dt.datetime.now().astimezone().strftime("%Y%m%d-%H%M%S%z")
        out = output_root / f"{stamp}-{args.label}-watchdog-timeout-{cycle}"
        print(
            "T64HOST,WATCHDOG_TIMEOUT,"
            f"cycle={cycle},age_s={timeout_age:.3f},last_seq="
            f"{last_sequence if last_sequence is not None else 'none'},capture={out}"
        )
        sys.stdout.flush()

        capture_rc = capture(port, out, elf)
        extractor_stderr_path = out / "extractor.stderr.txt"
        extractor_stderr = (
            extractor_stderr_path.read_text(errors="replace")
            if extractor_stderr_path.exists()
            else ""
        )
        live_line = next(
            (line for line in extractor_stderr.splitlines()
             if line.startswith("live checkpoint:")),
            None,
        )
        crash_line = next(
            (line for line in extractor_stderr.splitlines()
             if line.startswith("crash capsule:")),
            None,
        )

        event: dict[str, object] = {
            "captured_at": dt.datetime.now().astimezone().isoformat(),
            "cycle": cycle,
            "transport": "debug",
            "timeout_seconds": args.timeout,
            "timeout_age_seconds": timeout_age,
            "heartbeat_count": heartbeat_count,
            "last_progress_sequence": last_sequence,
            "capture_exit": capture_rc,
            "last_live_checkpoint": live_line,
            "crash_capsule": crash_line,
            "reboots_already_attempted": reboot_count,
            "max_reboots": args.max_reboots,
        }

        if reboot_count >= args.max_reboots:
            event["recovery"] = "stopped_before_additional_reboot"
            event_path = out / "watchdog.json"
            guard_repo_path(event_path)
            event_path.write_text(json.dumps(event, indent=2, sort_keys=True) + "\n")
            print(
                "T64HOST,WATCHDOG_ESCALATE,max_reboots_reached=1,"
                "inspect_capture_before_threshold_change=1"
            )
            return 3

        try:
            with RawSC64Serial(serial_device, max(2.0, args.recovery_timeout)) as link:
                if not args.no_resync:
                    link.resync()
                result = link.aux(AUX_REBOOT)
        except (OSError, SupervisorError) as exc:
            event["recovery"] = "warm_reboot_error"
            event["recovery_error"] = str(exc)
            event_path = out / "watchdog.json"
            guard_repo_path(event_path)
            event_path.write_text(json.dumps(event, indent=2, sort_keys=True) + "\n")
            print(f"T64HOST,WATCHDOG_ESCALATE,physical_reset_required=1,error={exc}")
            return 4

        acknowledged = bool(
            result["command_complete"] and result["echo"] == AUX_REBOOT
        )
        event["recovery"] = (
            "warm_reboot_acknowledged" if acknowledged else "warm_reboot_no_ack"
        )
        event["recovery_elapsed_ms"] = float(result["elapsed_ms"])
        event["recovery_echo"] = result["echo"]
        event_path = out / "watchdog.json"
        guard_repo_path(event_path)
        event_path.write_text(json.dumps(event, indent=2, sort_keys=True) + "\n")

        if not acknowledged:
            print("T64HOST,WATCHDOG_ESCALATE,physical_reset_required=1")
            return 4

        reboot_count += 1
        print(
            f"T64HOST,WATCHDOG_REBOOT,cycle={cycle},count={reboot_count},"
            f"grace_s={args.reboot_grace:.3f}"
        )
        sys.stdout.flush()
        time.sleep(args.reboot_grace)


def cmd_cart_reset(args: argparse.Namespace) -> int:
    if not args.confirm:
        raise SupervisorError(
            "cart-reset resets SummerCart64 state only and can disrupt a running "
            "console; re-run with --confirm"
        )
    port = choose_port(args.port)
    print("reset_scope=sc64_cart_state_only")
    print("n64_cpu_reset=no")
    cp = deployer_cmd(port, ["reset"], timeout=args.timeout)
    print_cp(cp)
    return cp.returncode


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
    u.add_argument(
        "--ares-timeout",
        type=float,
        default=300,
        help="maximum Ares smoke runtime before it is forcibly reaped",
    )
    u.set_defaults(func=cmd_upload)

    c = sub.add_parser("capture")
    c.add_argument("--output")
    c.add_argument("--label", default="manual")
    c.add_argument("--elf")
    c.set_defaults(func=cmd_capture)

    d = sub.add_parser("debug")
    d.add_argument("--seconds", type=float)
    d.set_defaults(func=cmd_debug)

    cc = sub.add_parser(
        "count-calibrate",
        help="calibrate guest CP0 Count against host monotonic time while idle",
    )
    cc.add_argument("--serial", help="explicit serial:// SC64 backend")
    cc.add_argument("--timeout", type=float, default=1.5)
    cc.add_argument("--duration", type=float, default=20.0)
    cc.add_argument("--samples", type=int, default=9)
    cc.add_argument("--no-resync", action="store_true")
    cc.add_argument(
        "--identity-telemetry",
        required=True,
        help=(
            "validated schema-19 telemetry.txt from the same physical control "
            "ROM; binds calibration ID to CPU + PI/RI identity"
        ),
    )
    cc.add_argument(
        "--output",
        default="/tmp/tensor64-count-calibration.json",
        help="JSON calibration artifact path",
    )
    cc.add_argument(
        "--allow-pi-abort",
        action="store_true",
        help="acknowledge AUX calibration can reset an in-flight PI DMA",
    )
    cc.set_defaults(func=cmd_count_calibrate)

    a = sub.add_parser(
        "aux",
        help="raw AUX recovery probe; never use during timed measurements",
    )
    a.add_argument("aux_command", choices=("ping", "halt", "reboot"))
    a.add_argument("--serial", help="explicit serial:// SC64 backend")
    a.add_argument("--timeout", type=float, default=1.5)
    a.add_argument("--no-resync", action="store_true")
    a.add_argument(
        "--allow-pi-abort",
        action="store_true",
        help="acknowledge AUX rescue may reset an in-flight PI DMA",
    )
    a.set_defaults(func=cmd_aux)

    g = sub.add_parser(
        "diagnose",
        help="probe SC64 USB/N64 AUX and recommend the next recovery escalation",
    )
    g.add_argument(
        "--last-recovery",
        choices=RECOVERY_ATTEMPTS,
        default="none",
        help="strongest recovery already attempted for this failure",
    )
    g.add_argument("--serial", help="explicit serial:// SC64 backend")
    g.add_argument("--timeout", type=float, default=2.0)
    g.add_argument("--no-resync", action="store_true")
    g.add_argument(
        "--allow-pi-abort",
        action="store_true",
        help="acknowledge diagnostic AUX PING may reset an in-flight PI DMA",
    )
    g.set_defaults(func=cmd_diagnose)

    wd = sub.add_parser(
        "watchdog",
        help="passively watch AUX progress and warm-reboot after a stalled lease",
    )
    wd.add_argument("--elf")
    wd.add_argument("--serial", help="explicit serial:// SC64 backend")
    wd.add_argument("--timeout", type=float, default=60.0,
                    help="seconds without an AUX progress packet before timeout")
    wd.add_argument("--max-reboots", type=int, default=1,
                    help="maximum automatic warm reboots before stopping")
    wd.add_argument("--recovery-timeout", type=float, default=2.0)
    wd.add_argument("--reboot-grace", type=float, default=1.0)
    wd.add_argument("--reboot-first", action="store_true",
                    help="warm-reboot once after arming so the first heartbeat is observed")
    wd.add_argument("--no-resync", action="store_true")
    wd.add_argument("--label", default="physical")
    wd.add_argument(
        "--output-root",
        default=str(DEFAULT_PHYSICAL_CAPTURE_ROOT),
        help="directory for timeout evidence captures",
    )
    wd.set_defaults(func=cmd_watchdog)

    r = sub.add_parser(
        "cart-reset",
        help="reset SC64 cart state only; this does not reset the N64 CPU",
    )
    r.add_argument("--confirm", action="store_true")
    r.add_argument("--timeout", type=float, default=8)
    r.set_defaults(func=cmd_cart_reset)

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
        lock = acquire_sc64_lock(args.command)
        return args.func(args)
    except (
        SupervisorError,
        SC64LockError,
        sc64_hold.HoldError,
        subprocess.TimeoutExpired,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"sc64_live: {exc}", file=sys.stderr)
        return 2
    finally:
        if lock is not None:
            try:
                release_sc64_lock(lock)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())

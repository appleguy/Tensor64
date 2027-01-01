#!/usr/bin/env python3
"""Shared cross-process ownership lock and session infrastructure for SummerCart64 operations."""

from __future__ import annotations

from contextlib import contextmanager
import datetime as dt
import fcntl
import glob
import hashlib
import json
import os
from pathlib import Path
import signal
import _thread
import subprocess
import sys
import threading
import time
import tempfile
from typing import Generator, TextIO
from t64_park_header import patch_park_header, patch_workload_header
from sc64_hold import SC64HoldError, console_hold_active, require_console_hold

DEFAULT_LOCK_PATH = Path("/Volumes/NVM/agent-work/tensor64-sc64-supervisor.lock")
LOCK_PATH = Path(os.environ.get("T64_SC64_LOCK_PATH", DEFAULT_LOCK_PATH))
SCRIPTS_DIR = Path(__file__).resolve().parent
PARK_ROM = Path("/Volumes/NVM/Tensor64-Private/working/sc64_park/current.z64")
PARK_SHA256 = PARK_ROM.with_suffix(".sha256")
PARK_UPLOAD_TIMEOUT = 8.0
AUX_REBOOT_TIMEOUT = 3.0
# Turn-based agents (e.g. the owner's manual Sol thread) cannot sit in a blocking wait, so a
# waiting batch always re-took the lock first. A reservation makes waiting acquirers yield.
RESERVATION_DIR = Path(os.environ.get("T64_SC64_RESERVATION_DIR", str(LOCK_PATH) + ".reservations"))
MAX_RESERVATION_MINUTES = 60.0


class SC64LockError(RuntimeError):
    """Raised when another process already owns the shared SC64 lock."""


class SC64DeviceError(RuntimeError):
    """Raised when the SummerCart64 device is inaccessible or non-responsive."""


def delegated_lock_options(fp: TextIO) -> dict:
    """Explicitly pass the owning flock descriptor to a direct child."""
    fd = fp.fileno()
    return {'env': dict(os.environ, T64_SC64_LOCK_HELD='1', T64_SC64_LOCK_FD=str(fd)),
            'pass_fds': (fd,)}


def delegated_process_options() -> dict:
    """Child options for the current session; absent descriptor stays fail-closed."""
    env = dict(os.environ, T64_SC64_LOCK_HELD='1')
    try:
        fd = int(env['T64_SC64_LOCK_FD'])
        os.fstat(fd)
    except (KeyError, ValueError, OSError):
        env.pop('T64_SC64_LOCK_FD', None)
        return {'env': env, 'pass_fds': ()}
    return {'env': env, 'pass_fds': (fd,)}


def verify_delegated_lock() -> None:
    """Reject environment-only or unrelated-process claims of parent ownership."""
    probe = None
    try:
        fd = int(os.environ['T64_SC64_LOCK_FD'])
        if fd < 3:
            raise ValueError('invalid descriptor')
        existing = os.fstat(fd)
        probe = os.open(LOCK_PATH, os.O_RDONLY | os.O_NOFOLLOW)
        current = os.fstat(probe)
        if (existing.st_dev, existing.st_ino) != (current.st_dev, current.st_ino):
            raise ValueError('descriptor does not name the shared lock')
        # Prove the inode is already locked, then prove this descriptor shares
        # that lock's open file description rather than merely naming the inode.
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            fcntl.flock(probe, fcntl.LOCK_UN)
            raise ValueError('parent has no live exclusive lock')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with os.fdopen(os.dup(probe), 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        if not isinstance(metadata, dict) or metadata.get('pid') != os.getppid():
            raise ValueError('lock owner is not this process direct parent')
    except (KeyError, OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise SC64LockError(f'invalid SC64 lock delegation: {exc}') from exc
    finally:
        if probe is not None:
            os.close(probe)


STATUS_MARKER = b"T64STATUS1"


def patch_workload_rom(rom_path: Path, rom_name: str | None = None, sha8: str | None = None, result: str = "RUN") -> Path:
    """Patch T64WORK1 in a temporary copy of the ROM if present and return path."""
    rom_path = Path(rom_path)
    data = bytearray(rom_path.read_bytes())
    stamp = dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
    name = rom_name or rom_path.stem
    sha = sha8 or hashlib.sha256(data).hexdigest()[:8]
    if patch_workload_header(data, deploy_time=stamp, rom_name=name, sha8=sha, result=result):
        with tempfile.NamedTemporaryFile(prefix="t64-work-", suffix=".z64", delete=False) as f:
            f.write(data)
            return Path(f.name)
    return rom_path


def require_rom_status(rom_path: Path) -> None:
    """Reject an unmarked ROM unless the explicit experiment override is set."""
    rom_path = Path(rom_path)
    digest = hashlib.sha256()
    found = False
    tail = b""
    with rom_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
            data = tail + chunk
            found |= STATUS_MARKER in data
            tail = data[-(len(STATUS_MARKER) - 1):]
    if found:
        return
    if os.environ.get("T64_ALLOW_NO_STATUS") == "1":
        print(f"[sc64_session] T64_ALLOW_NO_STATUS=1 override: {rom_path} sha256={digest.hexdigest()}",
              file=sys.stderr, flush=True)
        return
    raise SC64LockError(f"ROM lacks T64STATUS1: {rom_path}; set T64_ALLOW_NO_STATUS=1 for an experiment")


def is_pid_alive(pid: int) -> bool:
    """Check if a process with the given PID is currently alive on the system."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def sc64_serial_port() -> str:
    """Find the single connected SummerCart64 USB serial port."""
    require_console_hold("sc64_serial_port")
    ports = sorted(glob.glob("/dev/cu.usbserial-SC64*"))
    if not ports:
        raise SC64DeviceError("No SC64 serial port found matching /dev/cu.usbserial-SC64*")
    if len(ports) != 1:
        raise SC64DeviceError(f"Expected exactly one SC64 serial port; found: {ports}")
    return ports[0]


def check_sc64_device(skip_ping: bool = False, timeout: float = 2.0) -> str:
    """Pre-flight check: verify serial port is accessible and ping console."""
    require_console_hold("check_sc64_device")
    port = sc64_serial_port()

    # Check if port is held by an external process
    try:
        cp = subprocess.run(
            ["lsof", "-n", "-P", port],
            capture_output=True,
            text=True,
            check=False,
        )
        lines = cp.stdout.strip().splitlines()
        if len(lines) > 1:
            my_pid_str = str(os.getpid())
            foreign = [l for l in lines[1:] if my_pid_str not in l.split()]
            if foreign:
                raise SC64DeviceError(
                    f"SC64 port {port} is currently held by external process:\n" + "\n".join(foreign)
                )
    except FileNotFoundError:
        pass

    if not skip_ping:
        aux_ctrl = SCRIPTS_DIR / "sc64_aux_control.py"
        child_options = delegated_process_options()
        res = subprocess.run(
            [sys.executable, str(aux_ctrl), "ping", "--no-lock", "--timeout", str(timeout)],
            capture_output=True,
            text=True,
            **child_options,
        )
        if res.returncode != 0:
            # Check identify in case guest hasn't loaded but cart firmware is ready
            res_id = subprocess.run(
                [sys.executable, str(aux_ctrl), "identify", "--no-lock", "--timeout", str(timeout)],
                capture_output=True,
                text=True,
                **child_options,
            )
            if res_id.returncode != 0:
                raise SC64DeviceError(
                    f"SC64 on {port} unresponsive to AUX ping and identify: {res.stderr.strip() or res.stdout.strip()}"
                )
            print(f"[sc64_session] Pre-flight: SC64 hardware responded to identify ({res_id.stdout.strip()}), guest AUX not yet active", file=sys.stderr, flush=True)
        else:
            print(f"[sc64_session] Pre-flight: SC64 AUX ping responsive on {port}", file=sys.stderr, flush=True)

    return port


def _aux_reboot(port: str | None = None, timeout: float = AUX_REBOOT_TIMEOUT,
                *, log_result: bool = True) -> None:
    """Issue the legacy bounded AUX reboot."""
    aux_ctrl = SCRIPTS_DIR / "sc64_aux_control.py"
    child_options = delegated_process_options()
    cmd = [sys.executable, str(aux_ctrl), "reboot", "--no-lock", "--timeout", str(timeout)]
    if port:
        cmd.extend(["--port", port])
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, **child_options, timeout=timeout + 2.0)
        if log_result:
            if res.returncode == 0:
                print("[sc64_session] Teardown: Console AUX reboot issued successfully", file=sys.stderr, flush=True)
            else:
                print(f"[sc64_session] Teardown: Console AUX reboot returned {res.returncode}: {res.stderr.strip() or res.stdout.strip()}", file=sys.stderr, flush=True)
    except Exception as exc:
        if log_result:
            print(f"[sc64_session] Teardown: Warning during AUX reboot: {exc}", file=sys.stderr, flush=True)


def _park_digest() -> str | None:
    """Return the installed park ROM digest only when its pin matches the bytes."""
    try:
        expected = PARK_SHA256.read_text(encoding="ascii").strip().split()[0].lower()
        if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            return None
        digest = hashlib.sha256()
        with PARK_ROM.open("rb") as rom:
            for block in iter(lambda: rom.read(1024 * 1024), b""):
                digest.update(block)
        actual = digest.hexdigest()
        return actual if actual == expected else None
    except (OSError, IndexError, UnicodeError):
        return None


def _park_backend(port: str) -> str:
    """Prefer libftdi: a 180 KB upload takes 0.05 s there vs 18.9 s over serial:// (measured 2026-10-20)."""
    name = Path(port).name
    for prefix in ("cu.usbserial-", "tty.usbserial-"):
        if name.startswith(prefix) and len(name) > len(prefix):
            return f"ftdi://s:0x0403:0x6014:{name[len(prefix):]}"
    return f"serial://{port}"


def park_console(port: str | None = None, *,
                 fallback_timeout: float = AUX_REBOOT_TIMEOUT,
                 readback_path: Path | None = None,
                 allow_fallback: bool = True,
                 last_run: tuple[str, str, str] | None = None) -> bool:
    """Upload the idle ROM; optionally suppress the legacy reboot on failure."""
    digest = _park_digest() if os.environ.get("T64_SC64_TEARDOWN_PARK", "1") != "0" else None
    reboot_unacked = False
    if digest and port:
        deployer = SCRIPTS_DIR.parent / "dist" / "summercart64_payload" / "host-tools" / "sc64deployer"
        backend = _park_backend(port)
        start = time.monotonic()
        temp_path = None
        try:
            require_rom_status(PARK_ROM)
            template = PARK_ROM.read_bytes()
            if hashlib.sha256(template).hexdigest() != digest:
                raise SC64LockError("park template changed after digest verification")
            stamp = dt.datetime.now().astimezone().strftime("%y%m%d %H:%M:%S")
            patched = patch_park_header(template, stamp, *(last_run or ("--", "--", "UNKNOWN")))
            with tempfile.NamedTemporaryFile(prefix="t64-park-", suffix=".z64", delete=False) as f:
                temp_path = Path(f.name)
                f.write(patched)
            upload_rom = temp_path
            digest = hashlib.sha256(patched).hexdigest()
            cmd = [str(deployer), "-p", backend, "upload", "--reboot", "--no-shadow", str(upload_rom)]
            res = subprocess.run(cmd, capture_output=True, text=True,
                                 timeout=PARK_UPLOAD_TIMEOUT, check=False)
            reboot_unacked = "no response for [Reboot]" in ((res.stdout or "") + (res.stderr or ""))
            if res.returncode == 0 and reboot_unacked:
                print("[sc64_session] Teardown: park ROM loaded but console did not reboot "
                      "(no AUX reply); power cycle needed", file=sys.stderr, flush=True)
            elif res.returncode == 0:
                if readback_path is not None:
                    if readback_path.exists():
                        detail = f"park readback path already exists: {readback_path}"
                    else:
                        dump_cmd = [str(deployer), "-p", backend, "dump", "0x00000000",
                                    hex(len(patched)), str(readback_path)]
                        try:
                            readback = subprocess.run(dump_cmd, capture_output=True, text=True,
                                                      timeout=120.0, check=False)
                            actual = hashlib.sha256(readback_path.read_bytes()).hexdigest() \
                                if readback_path.is_file() else ""
                            if (readback.returncode == 0 and actual == digest and
                                    readback_path.stat().st_size == len(patched)):
                                print(f"[sc64_session] Teardown: park readback matched {digest[:8]}",
                                      file=sys.stderr, flush=True)
                                return True
                            detail = (f"park readback failed rc={readback.returncode}, "
                                      f"sha256={actual or 'missing'}")
                        except Exception as exc:  # noqa: BLE001
                            detail = f"{type(exc).__name__}: {exc}"
                else:
                    print(f"[sc64_session] Teardown: parked console on {digest[:8]}", file=sys.stderr, flush=True)
                    return True
            if res.returncode != 0:
                detail = f"rc={res.returncode}: {(res.stderr.strip() or res.stdout.strip())[-200:]}"
            elif reboot_unacked:
                detail = "no AUX reply to [Reboot]"
        except subprocess.TimeoutExpired:
            detail = f"timed out after {PARK_UPLOAD_TIMEOUT:.0f} s"
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
        if not reboot_unacked:
            print(f"[sc64_session] Teardown: park upload via {backend} failed after "
                  f"{time.monotonic() - start:.1f} s ({detail})", file=sys.stderr, flush=True)
    if allow_fallback and not reboot_unacked:
        _aux_reboot(port=port, timeout=fallback_timeout, log_result=False)
        print("[sc64_session] Teardown: fallback AUX reboot", file=sys.stderr, flush=True)
    elif not allow_fallback:
        print("[sc64_session] Teardown: park failed; no fallback reboot", file=sys.stderr, flush=True)
    return False


def teardown_console(port: str | None = None, timeout: float = AUX_REBOOT_TIMEOUT,
                     *, readback_path: Path | None = None,
                     fail_closed: bool = False,
                     last_run: tuple[str, str, str] | None = None) -> None:
    """Park the staged console, falling back to the legacy AUX reboot."""
    if fail_closed:
        if readback_path is None:
            raise SC64DeviceError("fail-closed teardown requires park readback")
        kwargs = {"last_run": last_run} if last_run is not None else {}
        if not park_console(port, fallback_timeout=timeout, readback_path=readback_path,
                            allow_fallback=False, **kwargs):
            raise SC64DeviceError("park or park readback failed; console state unknown")
    else:
        kwargs = {"last_run": last_run} if last_run is not None else {}
        park_console(port, fallback_timeout=timeout, readback_path=readback_path, **kwargs)


class SC64Session:
    """Represents an active, locked SummerCart64 session."""

    def __init__(self, action: str, port: str, lock_fp: TextIO):
        self.action = action
        self.port = port
        self.lock_fp = lock_fp
        self.start_time = time.monotonic()
        self.last_run: tuple[str, str, str] | None = None

    def record_rom(self, path: Path, result: str = "UNKNOWN") -> None:
        if result not in ("OK", "FAIL", "CRASH", "UNKNOWN"):
            raise ValueError("invalid park result")
        path = Path(path)
        self.last_run = (path.stem, hashlib.sha256(path.read_bytes()).hexdigest()[:8], result)

    def record_result(self, result: str) -> None:
        if result not in ("OK", "FAIL", "CRASH", "UNKNOWN"):
            raise ValueError("invalid park result")
        if self.last_run is not None:
            self.last_run = (*self.last_run[:2], result)

    def ping(self, timeout: float = 2.0) -> bool:
        aux_ctrl = SCRIPTS_DIR / "sc64_aux_control.py"
        res = subprocess.run(
            [sys.executable, str(aux_ctrl), "ping", "--no-lock", "--timeout", str(timeout)],
            capture_output=True,
            text=True,
            **delegated_process_options(),
        )
        return res.returncode == 0

    def reboot(self, timeout: float = 3.0) -> bool:
        aux_ctrl = SCRIPTS_DIR / "sc64_aux_control.py"
        res = subprocess.run(
            [sys.executable, str(aux_ctrl), "reboot", "--no-lock", "--timeout", str(timeout)],
            capture_output=True,
            text=True,
            **delegated_process_options(),
        )
        return res.returncode == 0

    def identify(self, timeout: float = 2.0) -> str:
        aux_ctrl = SCRIPTS_DIR / "sc64_aux_control.py"
        res = subprocess.run(
            [sys.executable, str(aux_ctrl), "identify", "--no-lock", "--timeout", str(timeout)],
            capture_output=True,
            text=True,
            **delegated_process_options(),
        )
        if res.returncode != 0:
            raise SC64DeviceError(f"Identify failed: {res.stderr.strip()}")
        return res.stdout.strip()


_session_state_lock = threading.RLock()
_active_session_depth: int = 0
_active_session_obj: SC64Session | None = None


def record_uploaded_rom(path: Path) -> None:
    """Record an upload only when it belongs to the active in-process session."""
    with _session_state_lock:
        if _active_session_obj is not None:
            _active_session_obj.record_rom(path)


def live_reservations() -> list[dict]:
    """Unexpired console reservations, oldest first; expired or unreadable files are removed."""
    now = time.time()
    live = []
    for path in sorted(RESERVATION_DIR.glob("*.json")):
        try:
            res = json.loads(path.read_text(encoding="utf-8"))
            if float(res["expires"]) > now:
                live.append(res)
                continue
        except (OSError, ValueError, KeyError, TypeError):
            pass
        try:
            path.unlink()
        except OSError:
            pass
    return sorted(live, key=lambda r: float(r.get("created", 0.0)))


def _reservation_path(who: str) -> Path:
    if not who or len(who) > 40 or any(not (c.isalnum() or c in "-_.") for c in who):
        raise ValueError(f"reservation name must be 1-40 chars of [A-Za-z0-9._-]: {who!r}")
    return RESERVATION_DIR / f"{who}.json"


def reserve_console(who: str, minutes: float) -> dict:
    """Hold the next console window for `who`; waiting acquirers by other names defer until expiry or release."""
    if not 0 < minutes <= MAX_RESERVATION_MINUTES:
        raise ValueError(f"minutes must be in (0, {MAX_RESERVATION_MINUTES:.0f}]")
    path = _reservation_path(who)
    RESERVATION_DIR.mkdir(parents=True, exist_ok=True)
    now = time.time()
    res = {"who": who, "created": now, "expires": now + minutes * 60.0,
           "expires_local": dt.datetime.fromtimestamp(now + minutes * 60.0).astimezone().isoformat(timespec="seconds")}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res), encoding="utf-8")
    tmp.replace(path)
    return res


def release_reservation(who: str) -> bool:
    try:
        _reservation_path(who).unlink()
        return True
    except FileNotFoundError:
        return False


def _blocking_reservation(wait_timeout: float) -> dict | None:
    """Only waiting acquirers yield; one-shot attempts (wait 0) do not. First come, first served (owner selector
    2026-10-22): a waiting acquirer that holds its own live reservation yields only to reservations made before it,
    so two reservation holders no longer defer to each other until one expires. Without a reservation it yields to all."""
    if wait_timeout <= 0.0:
        return None
    mine = os.environ.get("T64_SC64_RESERVATION_NAME", "")
    live = live_reservations()
    own = next((r for r in live if mine and r.get("who") == mine), None)
    others = [r for r in live if r.get("who") != mine
              and (own is None or float(r.get("created", 0.0)) < float(own.get("created", 0.0)))]
    return others[0] if others else None


SUPERVISOR_BIN = os.environ.get("T64_SUPERVISOR_BIN", "/Users/tech/.local/bin/supervisor")
LEASE_RESOURCE = "mac/sc64/console"
LEASE_TTL = "30m"
LEASE_RENEW_S = 60.0  # also how soon a preempted/cancelled holder notices (then its session is interrupted)
_LEASE_LOST = ("not active", "not found", "token mismatch")


class SC64LeaseLost(KeyboardInterrupt):
    """The fleet lease was cancelled or preempted mid-session; the session must stop (finally blocks run)."""


def _lease_lost_handler(signum, frame):
    raise SC64LeaseLost("SC64 fleet lease cancelled or preempted")


class _LeaseHeld(Exception):
    """supervisor reports mac/sc64/console held by someone else."""


def _lease_seat() -> str:
    return os.environ.get("T64_SEAT") or os.environ.get("T64_LEASE_HOLDER") or "t64-console"


def _lease_acquire(action: str) -> dict | None:
    """Take the fleet lease after the flock. Returns {id, token} or None if supervisor is unavailable
    (best effort: the flock stays the gate); raises _LeaseHeld when another holder has it."""
    seat = _lease_seat()
    cmd = [SUPERVISOR_BIN, "lease", "acquire", "-ttl", LEASE_TTL, "-free-on-lapse", "-notify", seat,
           "-purpose", action, LEASE_RESOURCE, seat]
    prio = os.environ.get("T64_LEASE_PRIORITY")
    if prio:
        cmd[3:3] = ["-priority", prio, "-preempt", "-grace", os.environ.get("T64_LEASE_GRACE", "5m")]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"[sc64_lock] lease acquire unavailable ({exc}); continuing on flock only", file=sys.stderr, flush=True)
        return None
    if r.returncode != 0:
        if "resource held" in (r.stderr or ""):
            raise _LeaseHeld(r.stderr.strip())
        print(f"[sc64_lock] lease acquire failed rc={r.returncode}: {r.stderr.strip()[:200]}; continuing on flock only",
              file=sys.stderr, flush=True)
        return None
    try:
        d = json.loads(r.stdout)
        return {"id": str(d["id"]), "token": str(d["token"]), "state": str(d.get("state", "active"))}
    except (ValueError, KeyError, TypeError):
        print(f"[sc64_lock] lease acquire: unparsable output {r.stdout[:120]!r}", file=sys.stderr, flush=True)
        return None


def _lease_start_renewer(lease: dict) -> threading.Event:
    stop = threading.Event()

    def _run() -> None:
        while not stop.wait(LEASE_RENEW_S):
            try:
                r = subprocess.run([SUPERVISOR_BIN, "lease", "renew", lease["id"], lease["token"]],
                                   capture_output=True, text=True, timeout=15)
            except (OSError, subprocess.SubprocessError):
                continue
            if r.returncode != 0 and any(k in (r.stderr or "") for k in _LEASE_LOST):
                # cancelled or preempted by a higher-priority acquirer: stop the session so its finally releases the flock
                print(f"[sc64_lock] fleet lease {lease['id']} lost ({r.stderr.strip()[:160]}); interrupting session",
                      file=sys.stderr, flush=True)
                if lease.get("sig"):
                    os.kill(os.getpid(), signal.SIGUSR1)  # wakes a blocked main thread; handler raises SC64LeaseLost
                else:
                    _thread.interrupt_main()
                return

    threading.Thread(target=_run, daemon=True).start()
    return stop


def _lease_await(lease: dict, timeout: float) -> None:
    """Block until a grace-preempt (pending) lease is handed over; raises SC64LockError otherwise."""
    if lease.get("state") != "pending":
        return
    r = subprocess.run([SUPERVISOR_BIN, "lease", "wait", "-timeout", f"{max(timeout, 1.0):.0f}s", lease["id"]],
                       capture_output=True, text=True, timeout=max(timeout, 1.0) + 30)
    if r.returncode != 0:
        _lease_withdraw(lease)
        raise SC64LockError(f"SC64 fleet lease {lease['id']} not handed over: {r.stderr.strip()[:200]}")
    lease["state"] = "active"


def _lease_withdraw(lease: dict | None) -> None:
    if not lease:
        return
    try:
        subprocess.run([SUPERVISOR_BIN, "lease", "cancel", lease["id"], _lease_seat(), "sc64_lock: acquirer gave up"],
                       capture_output=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        pass


def _lease_release(lease: dict | None, stop: threading.Event | None) -> None:
    if stop is not None:
        stop.set()
    if not lease:
        return
    try:
        subprocess.run([SUPERVISOR_BIN, "lease", "release", lease["id"], lease["token"]],
                       capture_output=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        pass


def acquire_sc64_lock(action: str, wait_timeout: float = 0.0) -> TextIO:
    """Acquire the shared SC64 lock with optional bounded waiting and record owner metadata."""
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fp = LOCK_PATH.open("a+", encoding="utf-8")
    start = time.monotonic()
    last_report = 0.0
    report_interval = 5.0
    early = None  # priority acquirer: lease taken (maybe pending grace preempt) while the flock is still held

    while True:
        reserved = _blocking_reservation(wait_timeout)
        if reserved is not None:
            elapsed = time.monotonic() - start
            if elapsed >= wait_timeout:
                fp.close()
                raise SC64LockError(f"Timed out after {wait_timeout:.1f}s deferring to SC64 reservation "
                                    f"by {reserved.get('who')} (expires {reserved.get('expires_local')})")
            now = time.monotonic()
            if now - last_report >= report_interval:
                last_report = now
                print(f"[sc64_lock] Deferring to reservation by {reserved.get('who')} "
                      f"(expires {reserved.get('expires_local')}) [{elapsed:.1f}s / {wait_timeout:.1f}s]",
                      file=sys.stderr, flush=True)
            time.sleep(1.0)
            continue
        try:
            fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            if early:
                try:
                    _lease_await(early, wait_timeout - (time.monotonic() - start))
                except SC64LockError:
                    fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
                    fp.close()
                    raise
                lease = early
                break
            try:
                lease = _lease_acquire(action)
            except _LeaseHeld as held:
                # fleet lease held elsewhere: yield exactly like a held flock
                fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
                if wait_timeout <= 0.0 or time.monotonic() - start >= wait_timeout:
                    fp.close()
                    raise SC64LockError(f"SC64 fleet lease held: {held}") from held
                time.sleep(5.0)
                continue
            break
        except BlockingIOError as exc:
            fp.seek(0)
            content = fp.read().strip()
            owner = {}
            if content:
                try:
                    owner = json.loads(content)
                except Exception:
                    owner = {"raw": content}

            owner_pid = owner.get("pid")
            owner_action = owner.get("action", "unknown")

            # Priority acquirer: preempt the holder through the fleet lease (it is mailed, and its
            # renewer interrupts its session after the grace), then keep waiting for the flock.
            if early is None and wait_timeout > 0.0 and os.environ.get("T64_LEASE_PRIORITY"):
                try:
                    early = _lease_acquire(action) or False
                except _LeaseHeld:
                    early = False

            # If no wait requested, fail immediately
            if wait_timeout <= 0.0:
                fp.close()
                msg = "SC64 supervisor lock is held" + (f": {content}" if content else "")
                raise SC64LockError(msg) from exc

            elapsed = time.monotonic() - start
            if elapsed >= wait_timeout:
                fp.close()
                _lease_withdraw(early or None)
                msg = f"Timed out after {wait_timeout:.1f}s waiting for SC64 lock"
                if owner:
                    msg += f" (held by PID {owner_pid}: {owner_action})"
                raise SC64LockError(msg) from exc

            now = time.monotonic()
            if now - last_report >= report_interval:
                last_report = now
                pid_status = "alive" if (isinstance(owner_pid, int) and is_pid_alive(owner_pid)) else "unknown/stale"
                print(
                    f"[sc64_lock] Waiting for SC64 lock... held by PID {owner_pid} ({pid_status}, '{owner_action}') "
                    f"[{elapsed:.1f}s / {wait_timeout:.1f}s]",
                    file=sys.stderr,
                    flush=True,
                )

            time.sleep(1.0)

    fp.seek(0)
    fp.truncate()
    fp.write(json.dumps({
        "pid": os.getpid(),
        "action": action,
        "started": dt.datetime.now().astimezone().isoformat(),
    }))
    fp.flush()
    fp._lease = lease
    fp._lease_prev_sig = None
    if lease and threading.current_thread() is threading.main_thread():
        fp._lease_prev_sig = signal.signal(signal.SIGUSR1, _lease_lost_handler)
        lease["sig"] = True
    fp._lease_stop = _lease_start_renewer(lease) if lease else None
    return fp


def release_sc64_lock(fp: TextIO) -> None:
    """Release the shared lock without unlinking its inode/path."""
    _lease_release(getattr(fp, "_lease", None), getattr(fp, "_lease_stop", None))
    prev = getattr(fp, "_lease_prev_sig", None)
    if prev is not None:
        try:
            signal.signal(signal.SIGUSR1, prev)
        except ValueError:  # released off the main thread
            pass
    try:
        fp.seek(0)
        fp.truncate()
        fp.flush()
        fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
    finally:
        fp.close()


@contextmanager
def sc64_session(
    action: str,
    wait_timeout: float = 300.0,
    hold_timeout: float = 1200.0,
    preflight_ping: bool = True,
    teardown_reboot: bool = True,
    park_readback_path: Path | None = None,
    fail_closed_teardown: bool = False,
) -> Generator[SC64Session, None, None]:
    """Robust, reentrant-safe context manager for SummerCart64 hardware sessions."""
    global _active_session_depth, _active_session_obj

    # One gate for every hardware path: scripts open the console through this session (or the
    # serial-port helpers below), so the owner hold cannot be skipped by a new entry point.
    require_console_hold(f"sc64_session:{action}")

    if fail_closed_teardown and (not teardown_reboot or park_readback_path is None):
        raise ValueError("fail-closed teardown requires parking and a readback path")

    nested = False
    session = None
    with _session_state_lock:
        if _active_session_depth > 0 and _active_session_obj is not None:
            if fail_closed_teardown:
                raise SC64LockError("fail-closed teardown must be configured on the outermost session")
            # Reentrant nested session within the same process
            _active_session_depth += 1
            session = _active_session_obj
            nested = True
            print(f"[sc64_session] Nested session entered (depth={_active_session_depth}, action='{action}')", file=sys.stderr, flush=True)

    if nested and session is not None:
        try:
            yield session
        finally:
            with _session_state_lock:
                _active_session_depth -= 1
                print(f"[sc64_session] Nested session exited (depth={_active_session_depth})", file=sys.stderr, flush=True)
        return

    # Outermost session acquisition
    fp = acquire_sc64_lock(action, wait_timeout=wait_timeout)
    # Preflight can raise before the session's normal cleanup is installed.
    # Release explicitly and remove the ownership markers even on interruption.
    try:
        os.environ["T64_SC64_LOCK_HELD"] = "1"
        os.environ["T64_SC64_SESSION_ACTIVE"] = str(os.getpid())
        if hasattr(fp, 'fileno'):
            os.environ['T64_SC64_LOCK_FD'] = str(fp.fileno())
        else:
            os.environ.pop('T64_SC64_LOCK_FD', None)
        port = check_sc64_device(skip_ping=not preflight_ping)
        session = SC64Session(action=action, port=port, lock_fp=fp)
    except BaseException:
        os.environ.pop("T64_SC64_LOCK_HELD", None)
        os.environ.pop("T64_SC64_SESSION_ACTIVE", None)
        os.environ.pop("T64_SC64_LOCK_FD", None)
        release_sc64_lock(fp)
        raise

    with _session_state_lock:
        _active_session_depth = 1
        _active_session_obj = session

    # Install cleanup before any later initialization can fail.  In particular,
    # Timer.start and signal registration may raise after ownership is recorded.
    watchdog_timer = None
    installed_handlers = []
    entered = False
    try:
        if hold_timeout > 0:
            def _hold_timeout_fired():
                print(f"\n[sc64_session] ERROR: Session exceeded hold_timeout ({hold_timeout:.1f}s); aborting!", file=sys.stderr, flush=True)
                os.kill(os.getpid(), signal.SIGTERM)

            watchdog_timer = threading.Timer(hold_timeout, _hold_timeout_fired)
            watchdog_timer.daemon = True
            watchdog_timer.start()

        def _signal_handler(signum, frame):
            print(f"\n[sc64_session] Signal {signum} received; initiating console teardown...", file=sys.stderr, flush=True)
            if signum == signal.SIGINT:
                raise KeyboardInterrupt()
            raise SystemExit(128 + signum)

        for signum in (signal.SIGINT, signal.SIGTERM):
            try:
                original = signal.getsignal(signum)
                signal.signal(signum, _signal_handler)
                installed_handlers.append((signum, original))
            except (ValueError, AttributeError):
                # signal handlers cannot be installed outside the main thread.
                break

        entered = True
        try:
            yield session
        except BaseException:
            if session.last_run is not None and session.last_run[2] == "UNKNOWN":
                session.record_result("FAIL")
            raise
    finally:
        try:
            try:
                if watchdog_timer is not None:
                    watchdog_timer.cancel()
            finally:
                for signum, original in reversed(installed_handlers):
                    try:
                        signal.signal(signum, original)
                    except (ValueError, AttributeError):
                        pass
        finally:
            try:
                if entered and teardown_reboot:
                    run_kwargs = {"last_run": session.last_run} if session.last_run is not None else {}
                    if fail_closed_teardown:
                        teardown_console(port=port, readback_path=park_readback_path,
                                         fail_closed=True, **run_kwargs)
                    elif park_readback_path is None:
                        teardown_console(port=port, **run_kwargs)
                    else:
                        teardown_console(port=port, readback_path=park_readback_path, **run_kwargs)
            finally:
                with _session_state_lock:
                    _active_session_depth = 0
                    _active_session_obj = None

                os.environ.pop("T64_SC64_LOCK_HELD", None)
                os.environ.pop("T64_SC64_SESSION_ACTIVE", None)
                os.environ.pop("T64_SC64_LOCK_FD", None)
                release_sc64_lock(fp)

#!/usr/bin/env python3
"""Central owner console hold for every SummerCart64 hardware path.

The hold is one record, read by the hardware entry points themselves rather than by each
script. `sc64_lock.sc64_session()` and the serial-port helpers call `require_console_hold()`
before they touch the console, so a new script cannot forget the gate.

Holds fail closed: a missing or unreadable record counts as held, because the standing owner
hold is "do not touch the console" and a lost file must not silently lift it.

Releasing requires an owner-confirmed power cycle (two explicit CLI flags) and is written to
the record as an audit trail. Offline work - file-backed images, `verify`, tests - never calls
this module and therefore keeps running while the hold is in force.

    python3 scripts/sc64_hold.py status
    python3 scripts/sc64_hold.py release --power-cycle-confirmed --approver "Scott Goodson" --note "console idle"
    python3 scripts/sc64_hold.py hold --reason "owner pause"
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import sys
import time

DEFAULT_HOLD_PATH = Path("/Volumes/NVM/Tensor64-Private/state/sc64-console-hold.json")
STANDING_REASON = "owner hold 2026-11-25: no SC64 retry, reboot, flash or reset"
ADMISSION_SUFFIX = ".admission"


class SC64HoldError(RuntimeError):
    """Raised when a hardware path is attempted while the console hold is active."""


class HoldError(SC64HoldError):
    """Admission-guard name kept for callers written against the newer API."""


def hold_path() -> Path:
    """Record location (env override exists so tests and dry runs never touch the real one)."""
    return Path(os.environ.get("T64_SC64_HOLD_PATH", str(DEFAULT_HOLD_PATH)))


def hold_state(path: Path | None = None) -> dict:
    """Return the hold record. Missing/unreadable/junk records read as active (fail closed)."""
    p = path or hold_path()
    try:
        rec = json.loads(p.read_text())
    except FileNotFoundError:
        return {"active": True, "since": None, "reason": STANDING_REASON,
                "source": f"no record at {p}"}
    except (OSError, ValueError) as exc:
        return {"active": True, "since": None, "reason": f"{STANDING_REASON} (record unreadable: {exc})",
                "source": str(p)}
    if not isinstance(rec, dict) or "active" not in rec:
        return {"active": True, "since": None,
                "reason": f"{STANDING_REASON} (record malformed)", "source": str(p)}
    rec.setdefault("source", str(p))
    return rec


def console_hold_active() -> bool:
    return bool(hold_state().get("active"))


def admission_path(path: Path | None = None) -> Path:
    """Sidecar flock that a hold transition takes exclusively."""
    p = path or hold_path()
    return p.with_name(p.name + ADMISSION_SUFFIX)


@contextmanager
def admission(timeout: float = 0.0, *, exclusive: bool = False,
              path: Path | None = None):
    """Shared guard for admitted hardware work; exclusive for a hold transition.

    Fail closed: the hold record must already be released. A transition that
    holds the exclusive guard makes a shared acquirer wait up to ``timeout``.
    """
    require_console_hold("admission", path)
    p = admission_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fp = p.open("a+")
    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        try:
            fcntl.flock(fp.fileno(), mode | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if timeout <= 0.0 or time.monotonic() >= deadline:
                fp.close()
                raise HoldError(f"SC64 hold admission busy: {p}") from None
            time.sleep(0.05)
    try:
        yield fp
    finally:
        try:
            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
        finally:
            fp.close()


@contextmanager
def delegated_admission(fd: int):
    """Reuse an inherited admission descriptor; the parent keeps ownership."""
    os.fstat(fd)
    yield fd


def require_console_hold(action: str, path: Path | None = None) -> None:
    """Raise SC64HoldError unless the hold has been released by an owner-confirmed power cycle."""
    st = hold_state(path)
    if not st.get("active"):
        return
    raise SC64HoldError(
        "SummerCart64 console hold is active - refusing hardware access for "
        f"'{action}'.\n"
        f"  reason: {st.get('reason')}\n"
        f"  since:  {st.get('since')}\n"
        f"  record: {st.get('source')}\n"
        "Release only after an owner-confirmed power cycle:\n"
        "  python3 scripts/sc64_hold.py release --power-cycle-confirmed "
        "--approver '<owner>' --note '<why>'\n"
        "Offline file-backed modes (image/usb-image/verify, unit tests) do not need the console."
    )


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write(p: Path, rec: dict) -> dict:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, p)
    return rec


def release_hold(*, power_cycle_confirmed: bool, approver: str, note: str = "",
                 path: Path | None = None) -> dict:
    """Lift the hold. Requires an explicit owner-confirmed power cycle, never a bare call."""
    if not power_cycle_confirmed:
        raise ValueError("release needs --power-cycle-confirmed (owner-confirmed power cycle)")
    if not approver.strip():
        raise ValueError("release needs --approver naming the owner who confirmed it")
    p = path or hold_path()
    return _write(p, {"active": False, "since": _now(), "reason": note.strip() or "released",
                      "released_by": approver.strip(), "released_at": _now()})


def set_hold(*, reason: str = "", path: Path | None = None) -> dict:
    """Re-assert the hold (reversible, safe without confirmation)."""
    p = path or hold_path()
    return _write(p, {"active": True, "since": _now(), "reason": reason.strip() or STANDING_REASON})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="print the hold record and exit 3 if the console is held")
    rel = sub.add_parser("release", help="lift the hold after an owner-confirmed power cycle")
    rel.add_argument("--power-cycle-confirmed", action="store_true",
                     help="the owner confirmed the console was power cycled")
    rel.add_argument("--approver", required=True, help="owner who confirmed the release")
    rel.add_argument("--note", default="", help="why the console may be used again")
    ho = sub.add_parser("hold", help="re-assert the hold")
    ho.add_argument("--reason", default="", help="why hardware is held")
    a = ap.parse_args(argv)

    if a.cmd == "status":
        st = hold_state()
        print(json.dumps(st, indent=1, sort_keys=True))
        return 3 if st.get("active") else 0
    if a.cmd == "release":
        rec = release_hold(power_cycle_confirmed=a.power_cycle_confirmed,
                           approver=a.approver, note=a.note)
        print(json.dumps(rec, indent=1, sort_keys=True))
        return 0
    rec = set_hold(reason=a.reason)
    print(json.dumps(rec, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

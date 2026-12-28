"""HW-owned session for the single reviewed TinyBrain V8 placement.

The operator enters through run_operator from the Mac checkout. The injected
bridge handles all streaming and must reap its children before returning or
raising. Importing this module has no operator side effects.
"""

from argparse import Namespace
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import run_q8_capture as capture
import tinybrain_inventory_log as inventory

OPERATOR = Path("/Users/tech/T64-build/scan32-v4")
HOLD = OPERATOR / "state/cdb3-hold.json"
BINARY = Path("/Users/tech/T64-build/sc64-create-new-scratch-20261228/sc64-create-new")
BINARY_ZHASH = "3c69d875a46d18290d5dcd2cd3c55706fc7ec65fe7190e14a196e5156c5d3c2d"
SERIAL = "SC64A9NQ69"
PORT = "/dev/cu.usbserial-" + SERIAL
URI = "ftdi://s:0x0403:0x6014:" + SERIAL
GUEST = "tinybrain-paths"
ROMS = {
    GUEST: Path("/Volumes/NVM/T64-build/tinybrain-paths-20261228/tinybrain_inventory.z64"),
    "idle": Path("/Users/tech/T64-build/i16-sc64-idle/idle.z64"),
}
FIRMWARE = (2, 20, 2)
SRAM = "7d73e714249bb3380bf59f6a10ef74abf297057b862ba9d662bfdb318e07b09c"
TARGET = "/T64/TB360V8.GGUF"
NATIVE = {"bytes": 239386336, "zhash": "443144f66687c37b1ca8efe9a84718955bebccbe8b55a51cf8198251118e80b9"}


def _transition(out, phase, fixture, checked_run, previous=None):
    args = Namespace(action="restore" if previous else "capture", fixture=fixture,
                     serial=SERIAL, rom=ROMS[fixture], out=out / phase,
                     timeout=60 if previous else 180, after=previous,
                     resume_silent_mixed=None, resume_staged=None, after_rejected_split=None)
    receipt = checked_run(args, expected_firmware=FIRMWARE, expected_sram=SRAM)
    if (receipt["status"] != "complete" or receipt["evidence"] != "physical-capture"
            or receipt["state"] != fixture or receipt["serial"] != SERIAL
            or tuple(receipt["firmware"]) != FIRMWARE
            or receipt["config_expected"] != capture.CONFIG
            or receipt["sram_before"] != SRAM or receipt["sram_after"] != SRAM
            or receipt["readback_verified"] is not True
            or (receipt["rom_bytes"], receipt["rom_zhash"]) != capture.IMAGES[fixture]
            or receipt["terminal"] not in capture.logs.terminals(fixture)):
        raise ValueError(f"{phase} did not verify the pinned console state")
    return args.out / "capture.json", receipt


def _listing(receipt):
    result = receipt["result"]
    if (not result["inventory_usable"] or result["begin"]["build"] != inventory.PATHS_BUILD
            or result["end"]["unmount"] != 0 or result["end"]["release"] != 0
            or result["end"]["denied"] != 0
            or tuple(d["path"] for d in result["directories"]) != inventory.DIRECTORIES
            or not result["directories"][1]["present"]
            or (result["fs"]["type"], result["fs"]["sector"], result["fs"]["spc"]) != (4, 512, 256)):
        raise ValueError("expected released inventory of the known exFAT /T64 directory")
    return result


def _matches(result):
    # Include the .GGU short-name candidate as a pre-upload conflict.
    aliases = {TARGET.casefold(), TARGET[:-1].casefold()}
    return [item for item in result["files"] if item["path"].casefold() in aliases]


def _bridge_result(result):
    if (result["target"] != TARGET or result["uploaded"] != NATIVE
            or result["readback"] != NATIVE):
        raise ValueError("bridge did not verify the exact native V8 upload and readback")
    if any(type(result[key]) not in (int, float) or not math.isfinite(result[key]) or result[key] < 0
           for key in ("precheck_s", "upload_s", "verify_s")):
        raise ValueError("bridge timings must be finite nonnegative seconds")
    return json.loads(json.dumps(result, allow_nan=False))


def _place(out, checked_run, bridge, before_bridge):
    """Orchestrate the already-locked path. Tests supply only synthetic receipts."""
    record = {"status": "incomplete", "phase": "pre-inventory", "board": "unverified",
              "media": "untouched-by-entry", "target": TARGET}
    manifest = out / "placement.json"

    def checkpoint(**fields):
        record.update(fields)
        pending = out / "placement.pending"
        pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        pending.replace(manifest)

    checkpoint()
    try:
        previous, pre = _transition(out, "pre-inventory", GUEST, checked_run)
        checkpoint(pre_inventory=str(previous), phase="precheck", board=GUEST)
        try:
            listing = _listing(pre)
            if _matches(listing) or not listing["free"]["fits"]:
                raise ValueError("target or case alias exists, or no contiguous run fits the artifact")
            before_bridge()
        except Exception:
            # The accepted read-only receipt establishes a safe idle transition.
            checkpoint(phase="precheck-idle", board="unverified")
            idle, _ = _transition(out, "pre-idle", "idle", checked_run, previous)
            checkpoint(pre_idle=str(idle), phase="precheck", board="verified-idle")
            raise

        checkpoint(phase="bridge", board="recovery-review-required", media="write-status-unknown")
        transfer = _bridge_result(bridge([str(BINARY), "--port", URI], previous))
        checkpoint(bridge=transfer, phase="pre-idle", board="unverified", media="content-verified")
        idle, _ = _transition(out, "pre-idle", "idle", checked_run, previous)
        checkpoint(pre_idle=str(idle), phase="post-inventory", board="unverified")
        previous, post = _transition(out, "post-inventory", GUEST, checked_run)
        checkpoint(post_inventory=str(previous), phase="post-idle", board="unverified")
        idle, _ = _transition(out, "post-idle", "idle", checked_run, previous)
        checkpoint(post_idle=str(idle), phase="extent", board="verified-idle")
        after = _listing(post)
        files = _matches(after)
        if (after["fs"] != listing["fs"] or len(files) != 1 or files[0]["path"] != TARGET
                or files[0]["bytes"] != NATIVE["bytes"] or files[0]["map"]["rc"] != 0
                or len(files[0]["extents"]) != 1
                or files[0]["extents"][0]["sectors"] != (NATIVE["bytes"] + 511) // 512):
            raise ValueError("post-inventory did not confirm the exact file in one extent")
        checkpoint(status="complete", phase="done", media="content-and-extent-verified",
                   extent=files[0]["extents"][0])
    except BaseException as exc:
        # The caller retains the named reservation for any reviewed recovery.
        # No speculative idle transition from an unconfirmed bridge or capture.
        checkpoint(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    return record


def run_operator(bridge, *, out: Path, source_revision: str, hold_timeout: float):
    """Run only from a separately authorized HW invocation with an existing reservation."""
    if (sys.platform != "darwin" or Path.cwd().resolve() != OPERATOR.resolve()
            or not re.fullmatch(r"[0-9a-f]{40}", source_revision) or not out.is_absolute()
            or not math.isfinite(hold_timeout) or hold_timeout <= 0):
        raise ValueError("expected the Mac operator checkout, pinned revision, absolute output and deadline")
    import sc64_hold
    import sc64_live
    import sc64_lock

    if sc64_hold.hold_path() != HOLD or os.environ.get("T64_SC64_SESSION_ACTIVE"):
        raise ValueError("expected canonical hold path and a new outer operator session")
    if os.environ.get("T64_LEASE_PRIORITY"):
        raise ValueError("placement uses an ordinary non-preemptive reservation")
    reservation = os.environ.get("T64_SC64_RESERVATION_NAME")

    def require_reservation():
        if not reservation or not any(r["who"] == reservation for r in sc64_lock.live_reservations()):
            raise ValueError("an existing live HW reservation is required")

    def check_binary():
        if not BINARY.is_file() or not os.access(BINARY, os.X_OK):
            raise ValueError("reviewed helper missing or not executable")
        output = subprocess.check_output(["zhash", str(BINARY)], timeout=60).split()
        if not output or output[0].decode("ascii") != BINARY_ZHASH:
            raise ValueError("reviewed helper digest mismatch")

    require_reservation()
    check_binary()
    for fixture, rom in ROMS.items():
        capture.load_image(fixture, rom)
    sc64_live.guard()
    revision = {"runner": source_revision, "transport": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip()}
    out.mkdir(exist_ok=False)
    with sc64_hold.admission(timeout=0, path=HOLD):
        sc64_hold.require_console_hold("TinyBrain V8 placement", HOLD)
        with sc64_lock.sc64_session("TinyBrain V8 placement", wait_timeout=2,
                                    hold_timeout=hold_timeout, preflight_ping=False,
                                    teardown_reboot=False) as locked:
            if locked.port != PORT:
                raise ValueError("unexpected console port")
            require_reservation()

            def checked_run(args, **expected):
                return capture.run(args, session=lambda *a, **kw: nullcontext(locked),
                                   serial=sc64_live.RawSC64Serial, revision=revision,
                                   physical=True, **expected)

            def before_bridge():
                sc64_hold.require_console_hold("TinyBrain V8 placement bridge", HOLD)
                require_reservation()
                check_binary()

            return _place(out, checked_run, bridge, before_bridge)

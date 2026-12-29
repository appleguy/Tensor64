"""Incident-bound cold return for .384; never run without separate review.

The caller holds the existing named reservation and supplies fresh evidence.
This entry does not flash, touch SD, change configuration, or issue AUX to
the failed guest. Any failed check retains custody and stops the sequence.
"""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

import run_q8_capture as capture

SERIAL = "SC64A9NQ69"
RESERVATION = "hw-384-01a2b8a5"
SAVE = "7d73e714249bb3380bf59f6a10ef74abf297057b862ba9d662bfdb318e07b09c"
FAILED = Path("/Volumes/NVM/T64-build/tinybrain-affine-usb-idle-20261228/capture.json")
PASS = Path("/Volumes/NVM/T64-build/tinybrain-affine-usb-hw-20261228/capture.json")
IDLE = Path("/Users/tech/T64-build/i16-sc64-idle/idle.z64")
FAILED_HASH = "dc9dc5b03bf0d9f4615989aa6d9642fc0918b3cea5fb34702b754f05588594b9"
FAILED_USB_HASH = "09ad19ea8b2145d15a62f02c5c36905c6c5e73ab1eb70df69cbf759eceeae791"
PASS_HASH = "82183e7d208e13eb16a71ef9d06fa880ffe32f060f21bd564c7a5cd8247eeeff"
PASS_USB_HASH = "16eee2bbfa95d498f10b888c93c8028b4b716f7d3e9a5b1b9cf746bf2cd05812"


def evidence():
    for path, expected in ((FAILED, FAILED_HASH), (FAILED.with_name("usb.log"), FAILED_USB_HASH),
                           (PASS, PASS_HASH), (PASS.with_name("usb.log"), PASS_USB_HASH)):
        if capture.digest(path.read_bytes()) != expected:
            raise ValueError("incident evidence differs: " + str(path))
    good, bad = json.loads(PASS.read_text()), json.loads(FAILED.read_text())
    if (good.get("status") != "complete" or good.get("target") != "tinybrain-affine-usb"
            or good.get("sram_before") != SAVE or good.get("sram_after") != SAVE
            or bad.get("status") != "failed" or bad.get("phase") != "ping"
            or bad.get("serial") != SERIAL or bad.get("reservation") != RESERVATION
            or bad.get("sram_before") != SAVE or bad.get("firmware") != [2, 20, 2]):
        raise ValueError("incident metadata mismatch")
    return capture.load_image("idle", IDLE)


def sequence(wire, power, checkpoint, image, resident="tinybrain-affine-usb", pre_off=False):
    """Single attempt; retain custody and the last attained power state on failure."""
    checkpoint("identity")
    if wire.exchange(b"v") != b"SCv2" or struct.unpack(">HHI", wire.exchange(b"V")) != (2, 20, 2):
        raise ValueError("cart identity or firmware differs")
    if not pre_off:
        size, digest = capture.IMAGES[resident]
        if capture.digest(wire.read_range(0, size)) != digest or wire.state() != SAVE:
            raise ValueError("resident or SRAM/config differs")
    checkpoint("power_off")
    power("off")
    checkpoint("verify_off")
    debug = wire.exchange(b"?")
    if (debug[7] >> 4) != 1:
        raise ValueError("CIC does not report power off")
    if pre_off:
        size, digest = capture.IMAGES[resident]
        if capture.digest(wire.read_range(0, size)) != digest:
            raise ValueError("resident differs with console off")
    if wire.state() != SAVE:
        raise ValueError("SRAM/config differs with console off")
    if (wire.exchange(b"?")[7] >> 4) != 1:
        raise ValueError("CIC no longer reports power off")
    checkpoint("stage_idle")
    wire.exchange(b"M", 0, len(image), image=image)
    checkpoint("verify_idle_image")
    if wire.read_range(0, len(image)) != image or wire.state() != SAVE:
        raise ValueError("staged image or SRAM/config mismatch")
    if (wire.exchange(b"?")[7] >> 4) != 1:
        raise ValueError("CIC changed before boot")
    checkpoint("power_on_listening")
    wire.listening = True
    power("on")
    checkpoint("idle_terminal")
    result = wire.result("idle", time.monotonic() + 60)
    if not result.get("idle"):
        raise ValueError("idle terminal not verified")
    checkpoint("verify_after_boot")
    if (wire.exchange(b"v") != b"SCv2" or
            struct.unpack(">HHI", wire.exchange(b"V")) != (2, 20, 2) or
            wire.read_range(0, len(image)) != image or wire.state() != SAVE):
        raise ValueError("post-boot image or SRAM/config mismatch")
    wire.exchange(b"X", capture.PING)
    if wire.state() != SAVE:
        raise ValueError("post-ping SRAM/config mismatch")
    checkpoint("verified")


def power(action):
    if action not in ("off", "on"):
        raise ValueError("unsupported power operation")
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "studio",
                             "/usr/local/bin/python3", "/Volumes/sNVM/Ops/tools/n64-plug", action],
                            capture_output=True, text=True, timeout=30, check=True)
    expected = "switch=False" if action == "off" else "switch=True"
    if expected not in result.stdout:
        raise ValueError("plug did not confirm " + action)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute-reviewed", action="store_true")
    parser.add_argument("--qi-pre-aux", action="store_true")
    args = parser.parse_args()
    global RESERVATION
    if args.qi_pre_aux:
        RESERVATION = "tensor64-hw-band"
    if not args.execute_reviewed or os.environ.get("T64_SC64_RESERVATION_NAME") != RESERVATION:
        raise ValueError("reviewed incident and named reservation required")
    capture.overlap_operator()
    if args.qi_pre_aux:
        failed = Path("/Volumes/NVM/T64-build/tinybrain-joint-whole-v6-qi-hw-20261229/capture.json")
        raw = failed.read_bytes()
        previous = json.loads(raw)
        if (capture.digest(raw) != "e28a94fb827126e3d75ba0541f95112602bf55e0810c9c4454256719ffe01ce6"
                or failed.with_name("usb.log").stat().st_size != 0
                or previous.get("status") != "failed" or previous.get("phase") != "capture"
                or previous.get("error") != "KeyError: 'tinybrain-joint-whole-v6-qi'"
                or previous.get("target") != "tinybrain-joint-whole-v6-qi"
                or previous.get("serial") != SERIAL or previous.get("sram_before") != SAVE
                or not previous.get("readback_verified")):
            raise ValueError("QI incident evidence differs")
        image = capture.load_image("idle", IDLE)
    else:
        image = evidence()
    args.out.mkdir(parents=False, exist_ok=False)
    receipt = {"status": "incomplete", "state": "unresolved", "phase": "prepared",
               "serial": SERIAL, "reservation": RESERVATION, "expected_sram": SAVE}

    def checkpoint(phase):
        receipt["phase"] = phase
        receipt["updated_utc"] = capture.utc()
        tmp = args.out / "capture.pending"
        tmp.write_text(json.dumps(receipt, indent=2) + "\n")
        tmp.replace(args.out / "capture.json")

    import sc64_live
    import sc64_lock
    checkpoint("lock")
    try:
        with (args.out / "usb.log").open("xb") as log:
            with sc64_lock.sc64_session("Tensor64 .384 cold idle", wait_timeout=2,
                                         preflight_ping=False, teardown_reboot=False,
                                         hold_timeout=900) as locked:
                if locked.port != "/dev/cu.usbserial-" + SERIAL:
                    raise ValueError("wrong SC64 serial port")
                with sc64_live.RawSC64Serial(locked.port, timeout=20) as link:
                    link.resync()
                    sequence(capture.Wire(link, log, "idle"), power, checkpoint, image,
                             "tinybrain-joint-whole-v6-qi" if args.qi_pre_aux else "tinybrain-affine-usb",
                             pre_off=args.qi_pre_aux)
        receipt.update(status="complete", state="idle", terminal="SAVE_DMA_COMPLETE,DONE",
                       sram_after=SAVE, readback_verified=True)
        checkpoint("done")
    except BaseException as exc:
        receipt.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
        checkpoint(receipt["phase"])
        raise


if __name__ == "__main__":
    main()

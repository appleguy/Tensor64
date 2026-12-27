#!/usr/bin/env python3
"""N1 matched slots. The assigned operator owns capture and separate idle restore.

No SD, save, firmware, power or configuration commands. The guest reads its
original card data. Its own screen is part of the experiment. Compose the
four pinned images in RAM only. See sc64/n1/slot_display/build.py.
"""
import argparse
import datetime as dt
import json
from pathlib import Path
import re
import struct
import subprocess
import time

if __package__:
    from . import n1_display_log as decoder
else:
    import n1_display_log as decoder

TRANSPORT = "118469f059ac72b1767b676163c447733f42d769"
HOST = Path("/Users/tech/T64-build/scan32-v4")
BUILD = Path("/Volumes/NVM/T64-build")
PROGRAM = BUILD / "n1-display-slots-20261227/n1_slots.z64"
BASE = BUILD / "holdout-sdvi-20261225-r4/narrow_control/token-rom.z64"
IDLE = HOST.parent / "i16-sc64-idle/idle.z64"
SELECT = 0x17FFFC
SIZE = 63_993_856
USB = 0x03800000
PINS = {
    "program": (393216, "38d0d97f5db609373b6e81a56e34a0a855778b85552da384aca386265c4255bc"),
    "base": (SIZE, "2770bfb7bb7912a15bcf4100a51463e75b047e2cc30877763b58355828b07e7e"),
    "idle": (131072, "8d6d74d3ca20ffa012089ba9bd24532344062bde789c68ae52cb19bc3cc5dc66"),
    "P062": (SIZE, "d0139296482e208bcb2c8e57e96ca0cd2ca2af7e6494f9f04103871e07d55c62"),
    "P060": (SIZE, "ce62854014b5cff6a2c67b2c588d4a44b9df36fe45ee3028676101c86755c942"),
    "W062": (SIZE, "1eacef93582fd04a1dcc4844a370e51b2df6619d76927975f73fe137f9658e4f"),
    "W060": (SIZE, "7ef45ec421f1ad1786f8fa456ad193c95dad1436e30e2cd137f2d261fe43b4ef"),
}
# SummerCart64 USB interface docs 03/04. Read only the enabled SRAM for a
# digest. The linked guest uses a list at 0x03f00000, past the logical image.
CONFIG = {2: 0, 5: 3, 6: 3, 14: 0}
SRAM = 0x03FE0000
PING, HALT, REBOOT = 0xFF000000, 0xFF000001, 0xFF000002
CHUNK = 496  # one aligned USB response with the eight-byte CMP header
DONE = b"SAVE_DMA_COMPLETE,DONE"
FAULTS = (b"EXCEPTION", b"T64BENCH,CRASH", b"T64BENCH,ASSERT", b"CRASH_AUTO_REBOOT")
RATE = 7000  # conservative transfer timeout floor in bytes/s
LABEL = "n1-display-slots-v1"


def digest(data):
    fields = subprocess.run(["zhash", "-"], input=data, capture_output=True,
                            timeout=120, check=True).stdout.split()
    if not fields or not re.fullmatch(rb"[a-f0-9]{64}", fields[0]):
        raise ValueError("invalid zhash result")
    return fields[0].decode("ascii")


def pinned(key, data):
    n, wanted = PINS[key]
    if len(data) != n or digest(data) != wanted:
        raise ValueError(f"{key} differs from pinned bytes")
    return data


def images(display):
    """Do all file reads and hashing before taking the console lock."""
    if display not in ("P", "W"):
        raise ValueError("expected P or W")
    idle = pinned("idle", IDLE.read_bytes())
    code = pinned("program", PROGRAM.read_bytes())
    packed = pinned("base", BASE.read_bytes())
    prefix = code.ljust(SELECT, b"\0")
    out = {"idle": idle}
    for suffix in ("062", "060"):
        arm = display + suffix
        out[arm] = pinned(arm, prefix + arm.encode("ascii") + packed[SELECT + 4:])
    return out


def verify(arm, raw):
    text = re.sub(rb"(?<=\n)\0+", b"", bytes(raw))
    if not text.endswith(b"\n") or any(word in text for word in FAULTS):
        raise ValueError("incomplete or faulted guest")
    if arm != "idle":
        return decoder.verify(arm, text)
    lines = [r for r in text.splitlines() if r.startswith((b"STATUS,", b"SAVE_DMA_COMPLETE,"))]
    if lines != [b"STATUS,heldout_x5_v6,passed", DONE]:
        raise ValueError("unexpected idle status")
    return {"arm": "idle", "terminal": DONE.decode()}


class Link:
    """Use the same locked raw port for AUX acknowledgements, log and readback."""
    def __init__(self, port):
        self.port = port
        self.reset()

    def reset(self):
        self.text = bytearray()
        self.other = {}
        self.output = None
        self.complete = False

    def frame(self, deadline):
        if time.monotonic() >= deadline:
            raise TimeoutError("SC64 response deadline")
        kind, tag, body = self.port._frame(deadline)
        if (kind, tag) == (b"PKT", b"G"):
            return None
        if (kind, tag) == (b"PKT", b"U"):
            if len(body) < 4 or int.from_bytes(body[1:4], "big") != len(body) - 4:
                raise ValueError("malformed debug packet")
            if body[0] != 1:
                name = f"{body[0]}:{len(body) - 4}"
                self.other[name] = self.other.get(name, 0) + 1
                return None
            if self.output is None:
                raise ValueError("unexpected guest text before reboot")
            self.output.write(body[4:])
            self.output.flush()
            self.text.extend(body[4:])
            if len(self.text) > 512 * 1024:
                raise ValueError("guest text limit")
            if any(word in self.text for word in FAULTS):
                raise ValueError("guest fault")
            self.complete = bool(re.search(rb"(?:^|\n)\0*" + DONE + rb"\r?\n", self.text))
            return None
        if kind == b"CMP" or (kind, tag) == (b"PKT", b"X"):
            return kind, tag, body
        raise ValueError(f"unexpected frame {kind!r}/{tag!r}")

    def command(self, tag, arg=0, size=0, payload=b""):
        if tag == b"M":
            if (arg, size) not in ((0, SIZE), (0, PINS["idle"][0]), (SELECT, 4), (USB, 512)):
                raise ValueError("write outside N1 fixture")
            if len(payload) != size:
                raise ValueError("wrong staged length")
        elif tag not in (b"v", b"V", b"c", b"m", b"X") or payload:
            raise ValueError("unsupported SC64 command")
        if tag == b"X" and arg not in (PING, HALT, REBOOT):
            raise ValueError("unexpected AUX value")
        timeout = self.port.timeout
        try:
            self.port.timeout = max(timeout, 5 + len(payload) / RATE)
            self.port._write_all(b"CMD" + tag + struct.pack(">II", arg, size) + payload)
            deadline = time.monotonic() + self.port.timeout
        finally:
            self.port.timeout = timeout
        result, echoed = None, tag != b"X"
        while result is None or not echoed:
            frame = self.frame(deadline)
            if frame is None:
                continue
            kind, code, body = frame
            if code != tag:
                raise ValueError("wrong reply tag")
            if kind == b"CMP" and result is None:
                result = body
            elif kind == b"PKT" and not echoed and body == struct.pack(">I", arg):
                echoed = True
            else:
                raise ValueError("duplicate response or wrong AUX echo")
        if len(result) != {b"v": 4, b"V": 8, b"c": 4, b"m": size}.get(tag, 0):
            raise ValueError("wrong response length")
        return result

    def blocks(self, base, end):
        for addr in range(base, end, CHUNK):
            try:
                yield addr, self.command(b"m", addr, min(CHUNK, end - addr))
            except TimeoutError as exc:
                raise TimeoutError(f"read timeout at {addr:#x}") from exc

    def state(self):
        if {k: int.from_bytes(self.command(b"c", k), "big") for k in CONFIG} != CONFIG:
            raise ValueError("unexpected boot, save or shadow configuration")
        return digest(b"".join(block for _, block in self.blocks(SRAM, SRAM + 32768)))

    def check(self, data, *, running_n1=False):
        # All bytes are checked before each boot. Only after the guest has
        # printed may this exact SDK scratch range differ from the image.
        if running_n1 and len(data) != SIZE:
            raise ValueError("wrong N1 image length")
        spans = [(0, USB), (USB + 512, SIZE)] if running_n1 else [(0, len(data))]
        for start, end in spans:
            for pos, block in self.blocks(start, end):
                if block != data[pos:pos + len(block)]:
                    raise ValueError(f"resident mismatch in block at {pos:#x}")

    def write(self, image, pos=0, count=None):
        data = image[pos:pos + count] if count else image
        self.command(b"M", pos, len(data), data)

    def boot(self, output, timeout):
        self.output = output
        self.command(b"X", REBOOT)
        deadline = time.monotonic() + timeout
        while not self.complete:
            if self.frame(deadline) is not None:
                raise ValueError("unexpected response during guest execution")


def stamp(receipt, directory, phase):
    receipt.update(phase=phase, updated_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    pending = directory / "capture.pending"
    pending.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    pending.replace(directory / "capture.json")


def transition(wire, roms, start, target, receipt, directory, timeout, *, continuing=False):
    """One transaction. Only continue in-place while the same session owns the port."""
    def phase(name):
        stamp(receipt, directory, name)

    wire.reset()
    if wire.command(b"v") != b"SCv2":
        raise ValueError("unexpected cart identifier")
    version = list(struct.unpack(">HHI", wire.command(b"V")))
    if version != receipt.get("expected_firmware", version):
        raise ValueError("cart firmware changed")
    receipt["firmware"] = version
    phase("check_resident")
    if not continuing:
        wire.check(roms[start], running_n1=(start != "idle"))
    receipt["sram_before"] = wire.state()
    if receipt["sram_before"] != receipt.get("expected_sram", receipt["sram_before"]):
        raise ValueError("SRAM changed since previous operation")
    phase("ping")
    wire.command(b"X", PING)
    receipt["state"] = "unresolved"
    phase("halt")
    wire.command(b"X", HALT)
    phase("stage")
    image = roms[target]
    if continuing:
        # Identical program, image tail and physical session. Restore only
        # the exact two ranges that can differ. Still verify every ROM byte.
        wire.write(image, SELECT, 4)
        wire.write(image, USB, 512)
        receipt["upload_bytes"] = 516
    else:
        wire.write(image)
        receipt["upload_bytes"] = len(image)
    phase("readback")
    wire.check(image)
    receipt["readback_verified"] = True
    phase("warm_boot")
    with (directory / "usb.log").open("xb") as log:
        wire.boot(log, timeout)
        receipt["terminal"] = DONE.decode()
        phase("verify_state")
        receipt["sram_after"] = wire.state()
        if receipt["sram_after"] != receipt["sram_before"]:
            raise ValueError("SRAM changed during experiment")
        receipt["state"] = target
        phase("verify_text")
        receipt["result"] = verify(target, wire.text)
        receipt["status"] = "complete"
        phase("done")


def prior(path, serial_number, revisions):
    r = json.loads(path.read_text())
    arm = r["target"]
    if not (arm in decoder.ARMS and r["schema"] == LABEL and r["serial"] == serial_number
            and r["revision"] == revisions and r["state"] == arm and r["readback_verified"]
            and r["rom_zhash"] == PINS[arm][1] and r["terminal"] == DONE.decode()
            and r["sram_before"] == r["sram_after"] == r.get("expected_sram", r["sram_before"])
            and re.fullmatch(r"[a-f0-9]{64}", r["sram_before"])):
        raise ValueError("preceding receipt does not establish a safe return to idle")
    # An invalid arithmetic result can still leave a fully finished N1 guest.
    # Preserve the failed receipt. Do not score or silently retry that arm.
    if r["status"] != "complete" and not (r["status"] == "failed" and r["phase"] == "verify_text"):
        raise ValueError("incomplete transition needs operator review")
    return r


def operate(args, revisions, session, serial):
    previous = None
    if args.action == "capture":
        display = args.display
        sequence = [display + n for n in ("062", "060", "060", "062")]
    else:
        previous = prior(args.after, args.serial, revisions)
        display = previous["target"][0]
        sequence = ["idle"]
    roms = images(display)
    start = previous["target"] if previous else "idle"
    root = args.out
    if not root.is_absolute():
        raise ValueError("use an absolute evidence directory")
    root.mkdir(exist_ok=False)
    # The watchdog is an upper bound, not a reservation or a delay. No
    # lock between capture and a separately requested, verified restoration.
    byte_budget = len(roms[start]) + len(roms[sequence[0]]) + sum(len(roms[k]) for k in sequence)
    limit = 360 + len(sequence) * args.timeout + byte_budget // RATE
    with session("Tensor64 N1 matched slots " + args.action, wait_timeout=2,
                 hold_timeout=limit, preflight_ping=False, teardown_reboot=False) as locked:
        if locked.port != "/dev/cu.usbserial-" + args.serial:
            raise ValueError("different cart from requested operator serial")
        with serial(locked.port, timeout=10) as port:
            wire = Link(port)
            port.resync()
            for index, target in enumerate(sequence):
                directory = root if target == "idle" else root / f"{index}-{target}"
                if directory != root:
                    directory.mkdir()
                n, pin = PINS[target]
                receipt = dict(schema=LABEL, status="running", start=start, target=target,
                               state="unverified", serial=args.serial, revision=revisions,
                               rom_bytes=n, rom_zhash=pin, timeout_seconds=args.timeout)
                if previous:
                    receipt.update(expected_sram=previous["sram_before"],
                                   expected_firmware=previous["firmware"])
                stamp(receipt, directory, "identify")
                try:
                    transition(wire, roms, start, target, receipt, directory,
                               args.timeout, continuing=(index > 0))
                except BaseException as error:
                    receipt.update(status="failed", error=f"{type(error).__name__}: {error}")
                    raise
                finally:
                    receipt["nontext_type_bytes"] = wire.other
                    stamp(receipt, directory, receipt["phase"])
                print(target, receipt["status"], directory / "capture.json", flush=True)
                previous, start = receipt, target


def main(argv=None, *, source_revision=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    check = commands.add_parser("check", help="offline operator path, revision and image composition")
    check.add_argument("display", choices=("P", "W"))
    replay = commands.add_parser("replay", help="offline text verification only")
    replay.add_argument("arm", choices=(*decoder.ARMS, "idle"))
    replay.add_argument("log", type=Path)
    for action in ("capture", "restore"):
        p = commands.add_parser(action, help="assigned physical operator only")
        if action == "capture":
            p.add_argument("display", choices=("P", "W"))
        else:
            p.add_argument("--after", type=Path, required=True, help="last arm capture.json")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--serial", required=True)
        p.add_argument("--timeout", type=int, default=150, choices=range(1, 301), metavar="SECONDS")
    args = parser.parse_args(argv)
    if args.action == "replay":
        print(json.dumps(verify(args.arm, args.log.read_bytes())))
        return
    # The Mac's established operator checkout is reached through a symlink.
    # Check its identity on the offline path too, before importing any drivers.
    if (not Path.cwd().samefile(HOST) or not re.fullmatch("[0-9a-f]{40}", source_revision or "")
            or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != TRANSPORT):
        parser.error("use the pinned Mac launcher and known operator checkout")
    if args.action == "check":
        print(json.dumps({"transport": TRANSPORT, "runner": source_revision,
                          "images": {k: PINS[k] for k in images(args.display)}}))
        return
    if not re.fullmatch("SC64[A-Za-z0-9]+", args.serial):
        parser.error("expected authorized SC64 serial")
    import sc64_live
    import sc64_lock
    sc64_live.guard()
    operate(args, {"transport": TRANSPORT, "runner": source_revision},
            sc64_lock.sc64_session, sc64_live.RawSC64Serial)


if __name__ == "__main__":
    main()

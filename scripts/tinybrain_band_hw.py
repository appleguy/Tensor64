"""Host-only band placement in an exclusive operator session."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import run_q8_capture as capture
import tinybrain_v8_hw as hw
import tinybrain_band_stream as band

MAPPER = Path("/Users/tech/T64-build/sc64-map-band-20261228/sc64-map-band")
MAPPER_HASH = "aad3b01078c33d61a80e687752e16920de8b10c2686a0a9e86d12f25f9ffed06"
if os.environ.get("T64_BAND_UP") == "1":
    MAPPER = Path("/Users/tech/T64-build/sc64-map-up-20261228/sc64-map-band")
    MAPPER_HASH = "4429cbf4de687c6aa0142852f53e731807afd45ec0c18a638a3728fb7b41ee8c"
FULL = os.environ.get("T64_FULL_PACKED") == "1" or bool(os.environ.get("T64_Q4_ORDER"))
if FULL:
    MAPPER = Path("/Users/tech/T64-build/sc64-map-full-20261228/sc64-map-band")
    MAPPER_HASH = "6ae1afb898e4e30e457bcf6e1c10f0d67b057bfb5241637d26d2a67304b72ac1"
if os.environ.get("T64_Q4_ORDER") == "fold":
    MAPPER = Path("/Users/tech/T64-build/sc64-map-fold-20261230/sc64-map-band")
    MAPPER_HASH = "9cf04073f658e5e29dcf3c43d829050050c673445b60f10752b8be3c57dee236"
if os.environ.get("T64_Q4_ORDER") == "top":
    MAPPER = Path("/Users/tech/T64-build/sc64-map-top-20261230/sc64-map-band")
    MAPPER_HASH = "d46fc25e638f23d25127c074d2e61c7322855ff8eaebb3da7b811231f0ecf1c6"
if os.environ.get("T64_Q4_ORDER") == "pv":
    MAPPER = Path("/Users/tech/T64-build/sc64-map-pv-20261230/sc64-map-band")
    MAPPER_HASH = "cf6870762bdad1031a74c57b6de73c02a4667ac4dafd2b8f92b7a818083b0cf7"
if os.environ.get("T64_Q4_ORDER") == "st":
    MAPPER = Path("/Users/tech/T64-build/sc64-map-st-20261230/sc64-map-band")
    MAPPER_HASH = "b598e49a857dd55945b6f5215d295ed5fca42480b9640741b51c3ac6e0a209a9"
if os.environ.get("T64_Q4_ORDER") == "p2":
    MAPPER = Path("/Users/tech/T64-build/sc64-map-p2-20261231/sc64-map-band")
    MAPPER_HASH = "9dbb6fda2fcfeb25bf34c5a2ff00ca6f51a7bc83d8f2e8a37954fb86e3532f1d"
if os.environ.get("T64_Q4_ORDER") == "hd":
    MAPPER = Path("/Users/tech/T64-build/sc64-map-hd-20261231/sc64-map-band")
    MAPPER_HASH = "04e54ebcc61d988a88a3e98c0db0890e4b237d8ab023cd445f14096afa5871fe"
if os.environ.get("T64_Q4_ORDER") == "p3":
    MAPPER = Path("/Users/tech/T64-build/sc64-map-p3-20261231/sc64-map-band")
    MAPPER_HASH = "2c46ad269b3c497ffada5cb4a2e9f28ba39194ac015e36bc049dcd54a6474d08"
if os.environ.get("T64_Q4_ORDER") == "q4t":
    MAPPER = Path("/Users/tech/T64-build/sc64-map-q4t-20261231/sc64-map-band")
    MAPPER_HASH = "158418dd69f62ae6b14c7af90617fd172c4c3a95c75d97b33e78f9c287b10d20"
if os.environ.get("T64_Q4_ORDER") == "p4":
    MAPPER = Path("/Users/tech/T64-build/sc64-map-p4-20261231/sc64-map-band")
    MAPPER_HASH = "e3085c389a10bffcfaace1b0434aec0c320c4d25f7fd2e29ef95f8bb14024623"
if os.environ.get("T64_Q4_ORDER") == "hd2":
    MAPPER = Path("/Users/tech/T64-build/sc64-map-hd2-20261231/sc64-map-band")
    MAPPER_HASH = "c4f8c075736e8db12d3b833e452d2edff3918fdf1232d6d9643821b88c708fcc"
if os.environ.get("T64_Q4_ORDER") == "hd3":
    MAPPER = Path("/Users/tech/T64-build/sc64-map-hd3-20261231/sc64-map-band")
    MAPPER_HASH = "fb556a94ee92be8dc3eb028ffbb38eb6b0bfa4b1c864703d08b14f1990952e24"
if os.environ.get("T64_Q4_ORDER") == "hd4":
    MAPPER = Path("/Users/tech/T64-build/sc64-map-hd4-20261231/sc64-map-band")
    MAPPER_HASH = "0c5b7131a62c17161ce46d4e487f7d99f314ad6b70b4769484605ae5abf16a37"
if os.environ.get("T64_Q4_ORDER") == "p5":
    MAPPER = Path("/Users/tech/T64-build/sc64-map-p5-20261231/sc64-map-band")
    MAPPER_HASH = "c2124356bc78ca6ae9a45c77816639e1b7e1d9e8a45fa81bdd413c9524e80fbd"

# Save baseline HW accepted after the Dec 30 power cut
# (router-rh048-postcut-preserve-20261230/capture.json).
SRAM = "1cc15cd4435378a50f4f2a97021bb4fc7cb14a94f4d50b94be738ead03dbc969"


def run(out, hold_timeout=3600):
    import sc64_hold
    import sc64_live
    import sc64_lock

    out = Path(out)
    who = os.environ.get("T64_SC64_RESERVATION_NAME")
    if (sys.platform != "darwin" or Path.cwd().resolve() != hw.OPERATOR.resolve() or not out.is_absolute()
            or sc64_hold.hold_path() != hw.HOLD or not who
            or os.environ.get("T64_SC64_SESSION_ACTIVE") or os.environ.get("T64_LEASE_PRIORITY")):
        raise ValueError("expected Mac operator checkout, hold and fresh named reservation")

    def reserved():
        if not any(item["who"] == who for item in sc64_lock.live_reservations()):
            raise ValueError("HW reservation is not live")

    reserved()
    for binary, expected in ((hw.BINARY, hw.BINARY_ZHASH), (MAPPER, MAPPER_HASH)):
        if subprocess.check_output(["zhash", str(binary)], timeout=60).split()[0].decode() != expected:
            raise ValueError(f"helper digest mismatch: {binary}")
    capture.load_image("idle", hw.ROMS["idle"])
    sc64_live.guard()
    out.mkdir(exist_ok=False)
    record = {"status": "incomplete", "phase": "precheck", "target": band.TARGET,
              "media": "untouched", "board": "unverified"}

    def checkpoint(**fields):
        record.update(fields)
        pending = out / "placement.pending"
        pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        pending.replace(out / "placement.json")

    def identity(locked, phase):
        with (out / (phase + ".log")).open("xb") as log:
            with sc64_live.RawSC64Serial(locked.port, timeout=10) as link:
                wire = capture.Wire(link, log, "idle")
                link.resync()
                if wire.exchange(b"v") != b"SCv2":
                    raise ValueError("unexpected cart identifier")
                firmware = struct.unpack(">HHI", wire.exchange(b"V"))
                if firmware != hw.FIRMWARE:
                    raise ValueError("unexpected firmware")
                size, expected = capture.IMAGES["idle"]
                if capture.digest(wire.read_range(0, size)) != expected:
                    raise ValueError("resident idle image mismatch")
                mapping = capture.overlap_admission(wire)
                if wire.state() != SRAM:
                    raise ValueError("configuration or SRAM mismatch")
                return {"firmware": firmware, "idle_zhash": expected,
                        "sram_zhash": SRAM, "mapping": mapping}

    checkpoint()
    try:
        with sc64_hold.admission(timeout=0, path=hw.HOLD):
            sc64_hold.require_console_hold("packed band placement", hw.HOLD)
            with sc64_lock.sc64_session("packed band placement", wait_timeout=2,
                                        hold_timeout=hold_timeout, preflight_ping=False,
                                        teardown_reboot=False) as locked:
                if locked.port != hw.PORT:
                    raise ValueError("unexpected console port")
                reserved()
                before = identity(locked, "precheck")
                checkpoint(precheck=before, phase="bridge", board="idle-image-verified",
                           media="write-status-unknown")
                transfer = band.receive([str(hw.BINARY), "--port", hw.URI],
                                        ready=lambda: print(band.stream.READY, flush=True))
                checkpoint(bridge=transfer, phase="map", media="content-verified")
                proc = subprocess.run([str(MAPPER), "--port", hw.URI, "map", band.TARGET,
                                       str(band.BAND.size), "0"], input=b"y\n", capture_output=True,
                                      timeout=1800 if FULL else 120, check=False)
                (out / "map.stdout").write_bytes(proc.stdout)
                (out / "map.stderr").write_bytes(proc.stderr)
                if proc.returncode or proc.stderr or b"{" not in proc.stdout:
                    raise ValueError("mapper failed or SD handback was not confirmed")
                mapping = json.loads(proc.stdout[proc.stdout.index(b"{"):])
                runs = mapping.get("runs")
                if (mapping.get("released") is not True or mapping.get("bytes") != band.BAND.size
                        or mapping.get("sector") != 0 or mapping.get("zhash") != band.BAND.zhash
                        or not isinstance(runs, list) or not runs
                        or any(not isinstance(r, list) or len(r) != 2 or type(r[0]) is not int
                               or type(r[1]) is not int or r[0] < 0 or r[1] <= 0 for r in runs)
                        or sum(r[1] for r in runs) != (band.BAND.size + 511) // 512
                        or (os.environ.get("T64_FULL_PACKED") != "1" and len(runs) != 1)):
                    raise ValueError("mapper did not confirm matching complete extents")
                checkpoint(mapping=mapping, phase="postcheck", media="content-and-extent-verified")
                after = identity(locked, "postcheck")
                if before != after:
                    raise ValueError("post-operation identity changed")
                checkpoint(status="complete", phase="done", board="idle-image-verified", postcheck=after)
    except BaseException as exc:
        checkpoint(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    return record


# Author: tensor64-hw, Codex GPT-6, session 01a2b8a5-0c9c-7ba2-bf14-55eac02f9eb0.

"""Small in-memory cart fixture. Neither device nor real save data is used."""
import argparse
from collections import deque
from contextlib import contextmanager
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import run_n1_display as runner
    from . import measure_n1_display as measure
    from .test_n1_display_log import synthetic
else:
    import run_n1_display as runner
    import measure_n1_display as measure
    from test_n1_display_log import synthetic


IDLE = b"idle" * 4
SERIAL = "SC64test"
REVISIONS = {"transport": runner.TRANSPORT, "runner": "test"}
TAIL = 32
USB = 530
SIZE = 1216


class Port:
    port = "/dev/cu.usbserial-" + SERIAL
    timeout = 1

    def __init__(self):
        self.frames = deque()
        self.ram = bytearray(IDLE.ljust(SIZE, b" "))
        self.uploads, self.boots = [], []
        self.corrupt = None
        self.fault = False
        self.runs = 0

    def resync(self):
        assert not self.frames

    @contextmanager
    def session(self, reason, **kwargs):
        assert kwargs["teardown_reboot"] is False
        self.runs += 1
        yield self

    @contextmanager
    def serial(self, port, *, timeout):
        assert port == self.port
        yield self

    def _frame(self, deadline):
        return self.frames.popleft()

    def debug(self, data, kind=1):
        self.frames.append((b"PKT", b"U", struct.pack(">I", kind << 24 | len(data)) + data))

    def _write_all(self, data):
        cmd, tag, addr, size = struct.unpack(">3scII", data[:12])
        assert cmd == b"CMD" and not self.frames
        result = b""
        if tag == b"v":
            result = b"SCv2"
        elif tag == b"V":
            result = struct.pack(">HHI", 2, 20, 2)
        elif tag == b"c":
            result = struct.pack(">I", runner.CONFIG[addr])
        elif tag == b"m":
            assert 0 < size <= 496
            if runner.SRAM <= addr < runner.SRAM + 32768:
                result = b"x" * size
            else:
                assert addr + size <= SIZE
                result = bytes(self.ram[addr:addr + size])
        elif tag == b"M":
            assert len(data) == 12 + size and addr + size <= SIZE
            self.ram[addr:addr + size] = data[12:]
            self.uploads.append((addr, size))
            if self.corrupt is not None:
                self.ram[self.corrupt] ^= 1
        elif tag == b"X":
            self.frames.append((b"PKT", b"X", struct.pack(">I", addr)))
            if addr == runner.REBOOT:
                self.debug(b"data", kind=5)
                if self.ram.startswith(IDLE):
                    self.boots.append("idle")
                    self.debug(b"STATUS,heldout_x5_v6,passed\nSAVE_DMA_COMPLETE,DONE\n")
                else:
                    arm = self.ram[TAIL - 4:TAIL].decode()
                    self.boots.append(arm)
                    # Only the SDK debug scratch inside the tail may change.
                    self.ram[USB:USB + 512] = b"l" * 512
                    text = synthetic(arm).replace(b"\nT ", b"\n\0T ")
                    if self.fault:
                        text = text.replace(b"eligible=62", b"eligible=60")
                    self.debug(text[:-7])
                    self.debug(text[-7:])
        else:
            raise AssertionError("unexpected configuration, SD or flash command")
        self.frames.append((b"CMP", tag, result))


class TestN1Capture(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix="n1-fixture-", dir=Path.cwd())
        self.addCleanup(self.folder.cleanup)
        self.work = Path(self.folder.name)
        self.hw = Port()
        roms = {"idle": IDLE}
        for arm in runner.decoder.ARMS:
            roms[arm] = b"B" * (TAIL - 4) + arm.encode() + bytes(SIZE - TAIL)
        pins = {k: (len(v), k + "test") for k, v in roms.items()}
        # Small artificial images and a deterministic, non-production sentinel.
        config = patch.multiple(runner, SIZE=SIZE, USB=USB, SELECT=TAIL-4, PINS=pins,
                                images=lambda display: roms, digest=lambda _: "a" * 64)
        config.start()
        self.addCleanup(config.stop)
        check = patch.object(runner.decoder, "_check_oracle")
        check.start()
        self.addCleanup(check.stop)

    def run_task(self, mode="capture", after=None, display="P"):
        args = argparse.Namespace(action=mode, serial=SERIAL, timeout=2, after=after,
                                  out=self.work / mode, display=display)
        runner.operate(args, REVISIONS, self.hw.session, self.hw.serial)

    def test_abba_then_explicit_idle(self):
        self.run_task()
        self.assertEqual(self.hw.boots, ["P062", "P060", "P060", "P062"])
        self.assertEqual(self.hw.uploads, [(0, SIZE)] + [(TAIL-4, 4), (USB, 512)] * 3)
        self.assertEqual(self.hw.runs, 1)
        logs = sorted(self.work.glob("capture/*/capture.json"))
        self.assertEqual(len(logs), 4)
        for path in logs:
            r = json.loads(path.read_text())
            self.assertEqual(r["result"]["steps"], 58)
            self.assertTrue(r["readback_verified"])
            self.assertEqual(r["nontext_type_bytes"], {"5:4": 1})
            self.assertEqual(r["sram_before"], r["sram_after"])
        self.run_task("restore", logs[-1])
        self.assertEqual(self.hw.boots[-1], "idle")
        self.assertEqual(self.hw.runs, 2)

    def test_bad_upload_stops_before_first_boot(self):
        self.hw.corrupt = USB
        with self.assertRaisesRegex(ValueError, "resident mismatch"):
            self.run_task(display="W")
        self.assertFalse(self.hw.boots)
        record = json.loads((self.work / "capture/0-W062/capture.json").read_text())
        self.assertEqual((record["status"], record["phase"]), ("failed", "readback"))

    def test_replay_matched_sessions_and_detect_drift(self):
        for display in ("P", "W"):
            self.run_task(display=display)
            self.run_task("restore", self.work / f"capture/3-{display}062/capture.json")
            (self.work / "capture").rename(self.work / f"{display.lower()}-hw")
            (self.work / "restore").rename(self.work / f"{display.lower()}-idle")
        data, metrics, _ = measure.measure(self.work, "PW")
        self.assertTrue(data["matched_across_displays"])
        self.assertEqual(metrics["measured_tokens"], 464)
        self.assertEqual(metrics["p_60_minus_62_ms"], 0)
        self.assertEqual(metrics["at_60_wide_minus_padded_ms"], 0)
        self.assertEqual(data["groups"]["W"]["pair_ms"], [0, 0])
        log = self.work / "p-hw/2-P060/usb.log"
        log.write_bytes(log.read_bytes().replace(b"res=800fa2b0", b"res=800fa2c0"))
        with self.assertRaisesRegex(ValueError, "receipt differs"):
            measure.measure(self.work, "P")
        receipt = log.with_name("capture.json")
        record = json.loads(receipt.read_text())
        record["result"] = runner.verify("P060", log.read_bytes())
        receipt.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "allocation"):
            measure.measure(self.work, "P")

    def test_restore_checks_both_sides_of_guest_scratch(self):
        self.run_task(display="W")
        self.hw.ram[USB + 512] ^= 1
        with self.assertRaisesRegex(ValueError, "resident mismatch"):
            self.run_task("restore", self.work / "capture/3-W062/capture.json")
        self.assertEqual(len(self.hw.boots), 4)

    def test_completed_bad_log_stops_before_second_arm(self):
        self.hw.fault = True
        with self.assertRaisesRegex(ValueError, "SLOTS"):
            self.run_task()
        self.assertEqual(self.hw.boots, ["P062"])
        failed = self.work / "capture/0-P062/capture.json"
        self.assertEqual(json.loads(failed.read_text())["phase"], "verify_text")
        self.run_task("restore", failed)
        self.assertEqual(self.hw.boots[-1], "idle")
        self.assertEqual(json.loads(failed.read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()

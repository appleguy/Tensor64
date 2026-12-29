"""Offline SC64 byte framing through the ring runner and full receipt decoder."""
import io
from pathlib import Path
import struct
import sys
import time
import unittest

from test_joint_ring_receipt import sample

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import run_q8_capture as runner
from sc64_live import RawSC64Serial


def frame(kind, body=b""):
    return kind + struct.pack(">I", len(body)) + body


def debug(chunk):
    return frame(b"PKTU", b"\x01" + len(chunk).to_bytes(3, "big") + chunk)


class ByteLink:
    """Only the byte source and sink are simulated. No device handle."""
    _frame = RawSC64Serial._frame
    timeout = 1

    def __init__(self, receipt, order):
        self._rxbuf = bytearray()
        self.pending = bytearray()
        self.writes = []
        ready, start, rest = receipt.split(b"\n", 2)
        self.boot = (frame(b"CMPX") + debug(ready[:6]) + debug(ready[6:] + b"\n")
                     + frame(b"PKTX", struct.pack(">I", runner.REBOOT)))
        packets = {"c": frame(b"CMPX"), "x": frame(b"PKTX", struct.pack(">I", 0x54425257)),
                   "s": debug(start[:4]) + debug(start[4:] + b"\n"),
                   "e": frame(b"PKTX", b"bad!")}
        self.trigger = b"".join(packets[k] for k in order)
        self.rest = b"".join(debug(rest[i:i+256]) for i in range(0, len(rest), 256))

    def _write_all(self, data):
        self.writes.append(data)
        self.pending.extend((self.boot, self.trigger)[len(self.writes) - 1])

    def _read_into_buffer(self, deadline):
        if not self.pending:
            if len(self.writes) != 2 or not self.rest:
                raise TimeoutError
            self.pending.extend(self.rest)
            self.rest = b""
        # Force split protocol headers and payloads, including split AUX echoes.
        self._rxbuf.extend(self.pending[:5])
        del self.pending[:5]


class RingWire(unittest.TestCase):
    def replay(self, active, order):
        fixture = "tinybrain-joint-ring-" + ("rolling" if active else "serial")
        raw = sample(active=active).encode() + b"\n"
        link = ByteLink(raw, order)
        wire = runner.Wire(link, io.BytesIO(), fixture)
        wire.listening = True
        wire.exchange(b"X", runner.REBOOT)
        try:
            result = wire.result(fixture, time.monotonic() + 2)
        finally:
            self.assertEqual(link.writes, [b"CMDX" + struct.pack(">II", v, 0)
                                           for v in (runner.REBOOT, 0x54425257)])
        self.assertEqual(wire.output.getvalue(), raw)
        self.assertEqual(runner.capture_terminal(fixture, result), raw.splitlines()[-1].decode())

    def test_interleaved_start(self):
        for active in (False, True):
            for order in ("csx", "xsc", "scx", "sxc", "cxs", "xcs"):
                with self.subTest(active=active, order=order):
                    self.replay(active, order)

    def test_start_does_not_replace_aux_echo(self):
        with self.assertRaisesRegex(ValueError, "incorrect AUX echo"):
            self.replay(True, "cse")
        with self.assertRaises(TimeoutError):
            self.replay(False, "cs")

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1

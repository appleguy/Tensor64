import struct
import unittest
from unittest.mock import patch

from scripts import sc64_cold_idle as cold


class FakeWire:
    def __init__(self, cic=1):
        self.cic = cic
        self.listening = False
        self.writes = []
        self.reads = 0

    def exchange(self, code, arg=0, size=0, *, image=None):
        if code == b"v": return b"SCv2"
        if code == b"V": return struct.pack(">HHI", 2, 20, 2)
        if code == b"?": return bytes(7) + bytes([self.cic << 4])
        if code == b"M": self.writes.append(image); return b""
        if code == b"X": return b""
        raise AssertionError(code)

    def read_range(self, _base, _size):
        self.reads += 1
        return b"resident" if self.reads == 1 else b"idle"

    def state(self): return cold.SAVE
    def result(self, target, _deadline):
        assert target == "idle" and self.listening
        return {"idle": True}


class ColdSequence(unittest.TestCase):
    def test_success_and_order(self):
        wire, events = FakeWire(), []
        with patch.object(cold.capture, "digest", return_value=cold.capture.IMAGES["tinybrain-affine-usb"][1]):
            cold.sequence(wire, lambda action: events.append("power_" + action), events.append, b"idle")
        self.assertEqual(wire.writes, [b"idle"])
        self.assertLess(events.index("verify_off"), events.index("stage_idle"))
        self.assertLess(events.index("verify_idle_image"), events.index("power_on"))
        self.assertEqual(events[-1], "verified")

    def test_cic_not_off_never_stages_or_powers_on(self):
        wire, events = FakeWire(cic=7), []
        with patch.object(cold.capture, "digest", return_value=cold.capture.IMAGES["tinybrain-affine-usb"][1]):
            with self.assertRaisesRegex(ValueError, "power off"):
                cold.sequence(wire, lambda action: events.append("power_" + action), events.append, b"idle")
        self.assertEqual(wire.writes, [])
        self.assertNotIn("power_on", events)

    def test_sram_mismatch_never_powers_off(self):
        wire, events = FakeWire(), []
        wire.state = lambda: "different"
        with patch.object(cold.capture, "digest", return_value=cold.capture.IMAGES["tinybrain-affine-usb"][1]):
            with self.assertRaisesRegex(ValueError, "SRAM"):
                cold.sequence(wire, lambda action: events.append("power_" + action), events.append, b"idle")
        self.assertNotIn("power_off", events)
        self.assertEqual(wire.writes, [])

    def test_off_sram_failure_never_stages(self):
        wire, events = FakeWire(), []
        with patch.object(wire, "state", side_effect=[cold.SAVE, "different"]), \
                patch.object(cold.capture, "digest", return_value=cold.capture.IMAGES["tinybrain-affine-usb"][1]):
            with self.assertRaisesRegex(ValueError, "SRAM"):
                cold.sequence(wire, lambda action: events.append("power_" + action), events.append, b"idle")
        self.assertEqual(wire.writes, [])
        self.assertNotIn("power_on", events)

    def test_bad_staged_readback_never_powers_on(self):
        wire, events = FakeWire(), []
        wire.read_range = lambda _base, _size: b"different"
        with patch.object(cold.capture, "digest", return_value=cold.capture.IMAGES["tinybrain-affine-usb"][1]):
            with self.assertRaisesRegex(ValueError, "staged image"):
                cold.sequence(wire, lambda action: events.append("power_" + action), events.append, b"idle")
        self.assertEqual(wire.writes, [b"idle"])
        self.assertNotIn("power_on", events)

    def test_sram_change_after_staging_never_powers_on(self):
        wire, events = FakeWire(), []
        with patch.object(wire, "state", side_effect=[cold.SAVE, cold.SAVE, "different"]), \
                patch.object(cold.capture, "digest", return_value=cold.capture.IMAGES["tinybrain-affine-usb"][1]):
            with self.assertRaisesRegex(ValueError, "SRAM"):
                cold.sequence(wire, lambda action: events.append("power_" + action), events.append, b"idle")
        self.assertEqual(wire.writes, [b"idle"])
        self.assertNotIn("power_on", events)

    def test_failed_power_off_never_stages(self):
        wire = FakeWire()
        def no_power(_action):
            raise RuntimeError("plug failure")
        with patch.object(cold.capture, "digest", return_value=cold.capture.IMAGES["tinybrain-affine-usb"][1]):
            with self.assertRaisesRegex(RuntimeError, "plug failure"):
                cold.sequence(wire, no_power, lambda _phase: None, b"idle")
        self.assertEqual(wire.writes, [])

    def test_lost_cic_after_staging_never_powers_on(self):
        wire, events = FakeWire(), []
        exchange = wire.exchange
        count = 0
        def cic_changes(code, arg=0, size=0, *, image=None):
            nonlocal count
            if code == b"?":
                count += 1
                if count == 3:
                    return bytes(7) + bytes([0x70])
            return exchange(code, arg, size, image=image)
        wire.exchange = cic_changes
        with patch.object(cold.capture, "digest", return_value=cold.capture.IMAGES["tinybrain-affine-usb"][1]):
            with self.assertRaisesRegex(ValueError, "before boot"):
                cold.sequence(wire, lambda action: events.append("power_" + action), events.append, b"idle")
        self.assertEqual(wire.writes, [b"idle"])
        self.assertNotIn("power_on", events)


if __name__ == "__main__":
    unittest.main()

"""Exercise H6W registration, USB receipt and separate idle on a synthetic link."""
import json
import unittest

from scripts import test_q8_capture as transport
from scripts.test_haidass_h6_window import receipt


TARGET = "haidass-h6-window"
runner = transport.runner


class H6WindowRegistry(unittest.TestCase):
    def test_bundle_and_both_terminals(self):
        self.assertEqual(runner.IMAGES[TARGET], (2228224, "e44e770c3485307a7dff841f3494352fcb80ede387797c81715d4bd7415f04b1"))
        sources = list(transport.run_q8_mac.SOURCES)
        self.assertLess(sources.index("haidass_h6_window_log"), sources.index("q8_capture_log"))
        for native in (True, False):
            raw = receipt(native, origin=2**32 - 123)
            report = runner.logs.verify(TARGET, raw)
            self.assertEqual(report["terminal"], runner.logs.terminals(TARGET)[int(not native)])
            self.assertEqual(report["timing_usable"], native)
            self.assertEqual(len(report["cases"]), 12)
            self.assertEqual(sum(len(c["pi"]) for c in report["cases"]), 40)
            with self.assertRaises(ValueError):
                runner.logs.verify("haidass-vocab-sum", raw)
            for bad in (raw[:-1], b"HVS,END,ok=1\n" + raw, b"T64BENCH,CRASH\n" + raw):
                with self.assertRaises(ValueError):
                    runner.logs.verify(TARGET, bad)


class H6WindowCapture(unittest.TestCase):
    invoke = transport.Capture.invoke

    def setUp(self):
        transport.Capture.setUp(self)
        image = b"T64STATUS1T64WORK1haidass_h6_window"
        self.images[TARGET] = image
        runner.IMAGES[TARGET] = (len(image), image.hex())

    def test_guarded_capture_and_idle(self):
        for native in (True, False):
            raw = receipt(native)
            r = self.invoke(TARGET, output=raw, label=f"capture-{native}")
            self.assertEqual(r["state"], TARGET)
            self.assertTrue(r["readback_verified"])
            self.assertEqual(r["sram_before"], r["sram_after"])
            self.assertFalse(r["automatic_restore"] or r["result"]["timing_usable"])
            self.assertEqual(r["terminal"], raw.decode().splitlines()[-1])
            idle = self.invoke("idle", start=TARGET, output=transport.IDLE,
                               after=self.out / "capture.json", label=f"idle-{native}")
            self.assertEqual(idle["state"], "idle")
            self.assertEqual(idle["expected_sram"], r["sram_before"])

    def test_failed_guest_and_profile(self):
        raw = receipt()
        for label, bad in (("fail", b"H6W,FAIL,reason=boot\n"),
                           ("end", raw.replace(b"errors=0", b"errors=1")),
                           ("profile", raw.replace(b"restored=1", b"restored=0", 1))):
            self.assertNotEqual(raw, bad)
            with self.assertRaises(ValueError):
                self.invoke(TARGET, output=bad, label=label)
            r = json.loads((self.out / "capture.json").read_text())
            self.assertEqual((r["status"], r["state"]), ("failed", "unresolved"))
            self.assertFalse(r["automatic_restore"])
            self.assertEqual((self.out / "usb.log").read_bytes(), bad)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.317

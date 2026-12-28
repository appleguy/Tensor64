"""Offline staging transport tests with generated transcripts and a fake serial link."""
import json
import unittest

from scripts import test_q8_capture as transport
from scripts.test_tinybrain_staging import receipt


TARGET = "tinybrain-staging"
runner = transport.runner


def stream(native=True):
    return ("\n".join(receipt(physical=native)) + "\n").encode()


class StagingCapture(unittest.TestCase):
    def test_staging_registry_and_replay(self):
        self.assertIn(TARGET, runner.IMAGES)
        sources = list(transport.run_q8_mac.SOURCES)
        self.assertLess(sources.index("tinybrain_staging_log"), sources.index("q8_capture_log"))
        for native in (True, False):
            data = stream(native)
            result = runner.logs.verify(TARGET, data)
            self.assertEqual(result["timing_usable"], native)
            self.assertEqual(result["terminal"], runner.logs.terminals(TARGET)[int(not native)])
            self.assertEqual(result["terminal"], data.decode().splitlines()[-1])
            self.assertEqual(result["end"]["release"], 0 if native else 2)
            self.assertEqual(result["end"]["cases"], 24 if native else 0)
            for other in ("tinybrain-inventory", "tinybrain-answer", "v6-head-sd"):
                with self.assertRaises(ValueError):
                    runner.logs.verify(other, data)

    def test_false_success_and_foreign_rows(self):
        data = stream()
        for bad in (data.splitlines()[-1] + b"\n", data[:-1],
                    data.replace(b"lba=6888736", b"lba=6888737"),
                    b"T64STG,ERROR,stage=extent\n"+data, b"TBA,END,ok=1\n"+data,
                    data + b"T64INV,END,ok=1\n", data + b"T64BENCH,CRASH\n"):
            self.assertNotEqual(bad, data)
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, bad)


class StagingReturn(unittest.TestCase):
    invoke = transport.Capture.invoke

    def setUp(self):
        transport.Capture.setUp(self)
        image = b"T64STATUS1T64WORK1T64 SD Stage"
        self.images[TARGET] = image
        runner.IMAGES[TARGET] = (len(image), image.hex())

    def test_verified_capture_then_explicit_idle(self):
        for native in (True, False):
            r = self.invoke(TARGET, output=stream(native), label=f"capture-{native}")
            self.assertEqual(r["state"], TARGET)
            self.assertTrue(r["readback_verified"])
            self.assertEqual(r["sram_before"], r["sram_after"])
            self.assertFalse(r["automatic_restore"] or r["result"]["timing_usable"])
            self.assertEqual(r["terminal"], r["result"]["terminal"])
            returned = self.invoke("idle", start=TARGET, output=transport.IDLE,
                                   after=self.out/"capture.json", label=f"idle-{native}")
            self.assertEqual(returned["state"], "idle")
            self.assertEqual(returned["expected_sram"], r["sram_before"])

    def test_bad_handback_fails_without_implicit_idle(self):
        data = stream()
        for name, bad in (("unmount", b"1"), ("release", b"1"), ("denied", b"1"),
                          ("restored", b"0"), ("errors", b"1")):
            before = (name + ("=1" if name == "restored" else "=0")).encode()
            output = data.replace(before, name.encode()+b"="+bad)
            self.assertNotEqual(output, data)
            with self.assertRaisesRegex(ValueError, "wrong or unsuccessful guest terminal"):
                self.invoke(TARGET, output=output, label=name)
            prior = self.out/"capture.json"
            r = json.loads(prior.read_text())
            self.assertEqual((r["status"], r["state"]), ("failed", "unresolved"))
            self.assertFalse(r["automatic_restore"])
            self.assertEqual(prior.with_name("usb.log").read_bytes(), output)
            with self.assertRaises(ValueError):
                self.invoke("idle", start=TARGET, after=prior, label=f"reject-{name}")
            self.assertFalse(self.link.synced)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.296

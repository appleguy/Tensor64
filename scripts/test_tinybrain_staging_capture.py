"""Offline staging transport tests with generated transcripts and a fake serial link."""
import json
import unittest

from scripts import test_q8_capture as transport
from scripts.test_tinybrain_staging import fast_receipt, receipt


TARGET = "tinybrain-staging"
FAST = "tinybrain-stage-fast"
runner = transport.runner


def stream(native=True, target=TARGET):
    generate = fast_receipt if target == FAST else receipt
    return ("\n".join(generate(physical=native)) + "\n").encode()


class StagingCapture(unittest.TestCase):
    def test_staging_registry_and_replay(self):
        self.assertNotEqual(runner.IMAGES[TARGET], runner.IMAGES[FAST])
        sources = list(transport.run_q8_mac.SOURCES)
        self.assertLess(sources.index("tinybrain_staging_log"), sources.index("q8_capture_log"))
        for target, count, sibling in ((TARGET, 24, FAST), (FAST, 90, TARGET)):
            for native in (True, False):
                data = stream(native, target)
                result = runner.logs.verify(target, data)
                self.assertEqual(result["timing_usable"], native)
                self.assertEqual(result["terminal"], runner.logs.terminals(target)[int(not native)])
                self.assertEqual(result["terminal"], data.decode().splitlines()[-1])
                self.assertEqual(result["end"]["release"], 0 if native else 2)
                self.assertEqual(result["end"]["cases"], count if native else 0)
                for other in (sibling, "tinybrain-inventory", "tinybrain-answer", "v6-head-sd"):
                    with self.assertRaises(ValueError):
                        runner.logs.verify(other, data)
                with self.assertRaises(ValueError):
                    runner.logs.verify(target, stream(False, sibling) + data)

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
    target = TARGET
    status = b"T64 SD Stage"
    invoke = transport.Capture.invoke

    def setUp(self):
        transport.Capture.setUp(self)
        image = b"T64STATUS1T64WORK1" + self.status
        self.images[self.target] = image
        runner.IMAGES[self.target] = (len(image), image.hex())

    def test_verified_capture_then_explicit_idle(self):
        for native in (True, False):
            r = self.invoke(self.target, output=stream(native, self.target), label=f"capture-{native}")
            self.assertEqual(r["state"], self.target)
            self.assertTrue(r["readback_verified"])
            self.assertEqual(r["sram_before"], r["sram_after"])
            self.assertFalse(r["automatic_restore"] or r["result"]["timing_usable"])
            self.assertEqual(r["terminal"], r["result"]["terminal"])
            returned = self.invoke("idle", start=self.target, output=transport.IDLE,
                                   after=self.out/"capture.json", label=f"idle-{native}")
            self.assertEqual(returned["state"], "idle")
            self.assertEqual(returned["expected_sram"], r["sram_before"])

    def test_bad_handback_fails_without_implicit_idle(self):
        data = stream(target=self.target)
        for name, bad in (("unmount", b"1"), ("release", b"1"), ("denied", b"1"),
                          ("restored", b"0"), ("errors", b"1")):
            before = (name + ("=1" if name == "restored" else "=0")).encode()
            output = data.replace(before, name.encode()+b"="+bad)
            self.assertNotEqual(output, data)
            with self.assertRaisesRegex(ValueError, "wrong or unsuccessful guest terminal"):
                self.invoke(self.target, output=output, label=name)
            prior = self.out/"capture.json"
            r = json.loads(prior.read_text())
            self.assertEqual((r["status"], r["state"]), ("failed", "unresolved"))
            self.assertFalse(r["automatic_restore"])
            self.assertEqual(prior.with_name("usb.log").read_bytes(), output)
            with self.assertRaises(ValueError):
                self.invoke("idle", start=self.target, after=prior, label=f"reject-{name}")
            self.assertFalse(self.link.synced)


class FastStagingReturn(StagingReturn):
    target = FAST
    status = b"T64 SD Stage FAST"

    def test_armed_after_transfer_rejects_clean_terminal(self):
        data = stream(target=FAST)
        bad = data.replace(b"off=0x5b00", b"off=0x5b06", 1)
        self.assertNotEqual(bad, data)
        with self.assertRaises(ValueError):
            self.invoke(FAST, output=bad, label="still-armed")
        r = json.loads((self.out / "capture.json").read_text())
        self.assertEqual((r["status"], r["state"]), ("failed", "unresolved"))
        self.assertFalse(r["automatic_restore"])


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.296, .306

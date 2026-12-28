"""Check the shared T64INV wire header cannot swap the two pinned guests."""
import json
import unittest

from scripts import test_q8_capture as transport
from scripts.test_tinybrain_inventory import receipt as original, V8
from scripts.test_tinybrain_paths import slots


TARGET = "tinybrain-paths"
runner = transport.runner


def receipt(*, failed=False):
    """Synthetic project-directory scan with one size-only match or a listing error."""
    lines = slots(item=("weights.bin", *V8[1:]))
    if failed:
        lines = [r for r in lines if not r.startswith("T64INV,DIR,") or r.startswith(
            ("T64INV,DIR,id=0,", "T64INV,DIR,id=1,"))]
        lines[-3] = lines[-3].replace("rc=0", "rc=1")
        lines[-1] = lines[-1].replace("list=0", "list=1").replace("ok=1", "ok=0")
    return ("\n".join(lines)+"\n").encode()


class Paths(unittest.TestCase):
    invoke = transport.Capture.invoke

    def setUp(self):
        transport.Capture.setUp(self)
        image = b"T64STATUS1T64WORK1T64 paths"
        self.images[TARGET] = image
        runner.IMAGES[TARGET] = (len(image), image.hex())

    def test_equal_terminals_different_builds_and_directory_contracts(self):
        first, second = original().encode(), receipt()
        self.assertEqual(first.splitlines()[-1], second.splitlines()[-1])
        for name, data in ((TARGET, first), ("tinybrain-inventory", second)):
            with self.assertRaises(ValueError):
                runner.logs.verify(name, data)
        r = self.invoke(TARGET, output=second)
        self.assertEqual(r["terminal"], second.splitlines()[-1].decode())
        self.assertEqual(r["result"]["files"][0]["path"], "/T64/weights.bin")
        self.assertEqual(r["result"]["listing"], "size_candidate")
        self.assertFalse(r["result"]["timing_usable"])
        self.assertEqual(len(r["result"]["directories"]), 6)
        idle = self.invoke("idle", start=TARGET, after=self.out/"capture.json", output=transport.IDLE)
        self.assertEqual(idle["state"], "idle")

    def test_rejected_scan_only_for_explicit_idle_after_release(self):
        for release in (0, 1):
            raw = receipt(failed=True).replace(b"release=0", f"release={release}".encode())
            with self.assertRaisesRegex(ValueError, "wrong or unsuccessful guest terminal"):
                self.invoke(TARGET, output=raw, label=f"capture-{release}")
            prior = self.out/"capture.json"
            with self.assertRaises(ValueError):
                self.invoke("idle", start=TARGET, after=prior, label=f"wrong-{release}")
            self.assertFalse(self.link.synced)
            if release:
                with self.assertRaises(ValueError):
                    self.invoke("idle", start=TARGET, rejected_guest=prior, label="unclean")
                self.assertFalse(self.link.synced)
            else:
                r = self.invoke("idle", start=TARGET, rejected_guest=prior, output=transport.IDLE)
                self.assertEqual(r["state"], "idle")
                self.assertEqual(json.loads(prior.read_text())["status"], "failed")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.299

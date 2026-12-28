"""Check both free-answer transports against generated transcripts and a fake link."""
from contextlib import redirect_stderr
from io import StringIO
import json
import unittest
from unittest.mock import patch

from scripts import test_q8_capture as transport
from scripts.test_tinybrain_answer import fast_receipt, receipt


ORIGINAL = "tinybrain-answer"
FAST = "tinybrain-answer-fast"
GUESTS = {ORIGINAL: receipt, FAST: fast_receipt}
runner = transport.runner


def stream(rows):
    return ("\n".join(rows) + "\n").encode()


class AnswerRegistry(unittest.TestCase):
    def test_stream_digest_skips_catalog(self):
        with patch.object(runner.subprocess, "run") as run:
            run.return_value.stdout = b"a" * 64 + b"  -\n"
            self.assertEqual(runner.digest(b"arbitrary bytes"), "a" * 64)
            run.assert_called_once_with(["zhash", "--no-catalog", "-"], input=b"arbitrary bytes",
                                        capture_output=True, timeout=60, check=True)

    def test_pins_and_deadlines(self):
        self.assertEqual(runner.IMAGES[FAST], (393216, "6708210d8ab80ddced9cc17055e28821b84fb3163c0d7c6d9a4af7e8d5cccd79"))
        self.assertNotEqual(runner.IMAGES[FAST], runner.IMAGES[ORIGINAL])
        for target in GUESTS:
            self.assertEqual(runner.logs.terminals(target), ())
            err = StringIO()
            with redirect_stderr(err), self.assertRaises(SystemExit):
                runner.main(["capture", target, "--timeout", "1800",
                             "--serial", "invalid", "--rom", "-", "--out", "-"])
            self.assertIn("expected the authorized SC64 serial", err.getvalue())

    def test_free_reply_and_foreign_rows(self):
        for target, make in GUESTS.items():
            sibling = FAST if target == ORIGINAL else ORIGINAL
            for rows, reference in ((make(), True), (make((42, 1), (b"Other", b"")), False)):
                raw = stream(rows)
                result = runner.sd_answer(raw, target)
                self.assertTrue(result["completed_sd_answer"] and result["timing_usable"])
                self.assertEqual(result["terminal"], rows[-1])
                self.assertEqual(result["reference"]["ids_equal"], reference)
                if target == FAST:
                    self.assertTrue(result["fast_used"] and result["fast_timing_usable"])
                with self.assertRaises(ValueError):
                    runner.logs.verify(sibling, raw)
                with self.assertRaises(ValueError):
                    runner.logs.verify(target, stream(GUESTS[sibling]()[:1]) + raw)
        native = runner.sd_answer(stream(fast_receipt(available=False)), FAST)
        self.assertTrue(native["completed_sd_answer"] and native["timing_usable"])
        self.assertFalse(native["fast_used"] or native["fast_timing_usable"])

    def test_cap_is_a_timed_truncation(self):
        for target, make in GUESTS.items():
            raw = stream(make((42,) * 105, (b"O",) * 105, reason="cap"))
            result = runner.sd_answer(raw, target)
            self.assertTrue(result["timing_usable"])
            self.assertFalse(result["completed_sd_answer"])
            self.assertEqual(result["end"]["positions"], 128)


class AnswerCapture(unittest.TestCase):
    invoke = transport.Capture.invoke

    def setUp(self):
        transport.Capture.setUp(self)
        for guest in GUESTS:
            image = b"T64STATUS1T64WORK1" + guest.encode()
            self.images[guest] = image
            runner.IMAGES[guest] = (len(image), image.hex())

    def test_unsampled_fast_close_is_recovery_only(self):
        guest = "tinybrain-fast-close"
        image = b"T64STATUS1T64WORK1" + guest.encode()
        self.images[guest] = image
        runner.IMAGES[guest] = (len(image), image.hex())
        raw = stream([
            "TBFC,BOOT,build=tbfc28,memory=8388608,boot=0x03071240,available=1",
            "TBFC,PI,at=before,tuple=0x03071240,status=0x00000008,armed=0",
            "TBFC,PI,at=exit,tuple=0x020f0c05,status=0x0000000c,armed=0",
        ]) + b"\n".join(runner.TBFC_FAILED_END) + b"\n"
        with self.assertRaisesRegex(ValueError, "TBFC failed observation"):
            self.invoke(guest, output=raw)
        failed = self.out / "capture.json"
        with self.assertRaisesRegex(ValueError, "unexpected guest failure log"):
            self.invoke("idle", start=guest, rejected_guest=failed, label="other")
        self.assertFalse(self.link.synced)
        with patch.object(runner, "TBFC_FAILED_LOG", raw.hex()):
            with self.assertRaises(ValueError):
                self.invoke("idle", start=guest, rejected_guest=failed, fault="resident", label="changed")
            data = self.invoke("idle", start=guest, rejected_guest=failed, output=transport.IDLE)
        self.assertEqual(data["sram_after"], data["expected_sram"])
        self.assertEqual(data["state"], "idle")
        self.assertEqual(json.loads(failed.read_text())["status"], "failed")

    def test_failed_final_fast_observation_is_recovery_only(self):
        raw = stream(fast_receipt()[:-2]) + b"\n".join(runner.TBAF_FAILED_END) + b"\n"
        with self.assertRaisesRegex(ValueError, "TBA invalid END or failed cleanup"):
            self.invoke(FAST, output=raw)
        failed = self.out / "capture.json"
        with self.assertRaisesRegex(ValueError, "unexpected guest failure log"):
            self.invoke("idle", start=FAST, rejected_guest=failed, label="other")
        self.assertFalse(self.link.synced)
        with patch.object(runner, "TBAF_FAILED_LOG", raw.hex()):
            with self.assertRaises(ValueError):
                self.invoke("idle", start=FAST, rejected_guest=failed, fault="resident", label="changed")
            data = self.invoke("idle", start=FAST, rejected_guest=failed, output=transport.IDLE)
        self.assertEqual(data["sram_after"], data["expected_sram"])
        self.assertEqual(data["state"], "idle")
        self.assertEqual(json.loads(failed.read_text())["status"], "failed")

    def test_explicit_idle_requires_complete_handback(self):
        for target, make in GUESTS.items():
            rows = make((42, 1), (b"Other", b""))
            r = self.invoke(target, output=stream(rows), label=target)
            self.assertEqual((r["state"], r["terminal"]), (target, rows[-1]))
            self.assertEqual(r["sram_before"], r["sram_after"])
            self.assertEqual(r["result"]["ids"], [42, 1])
            self.assertFalse(r["automatic_restore"] or r["result"]["timing_usable"])
            self.assertFalse(r["result"]["completed_sd_answer"])
            if target == FAST:
                self.assertFalse(r["result"]["fast_timing_usable"])
            prior = self.out / "capture.json"
            idle = self.invoke("idle", start=target, after=prior, output=transport.IDLE, label="idle-" + target)
            self.assertEqual(idle["state"], "idle")
            prior.with_name("usb.log").write_bytes(stream(rows[-1:]))
            with self.assertRaises(ValueError):
                self.invoke("idle", start=target, after=prior, label="bare-" + target)
            self.assertFalse(self.link.synced)

    def test_capture_rejects_host_and_failed_mount(self):
        for target, make in GUESTS.items():
            for rows in (make(mode="host"), make((), (), mode="unsupported", reason="mount")):
                raw = stream(rows)
                if target == FAST and "mode=host," in rows[-1]:
                    # The new guest has no host protocol, even on replay.
                    with self.assertRaises(ValueError):
                        runner.logs.verify(target, raw)
                    with self.assertRaises(ValueError):
                        self.invoke(target, output=raw, label="fast-host")
                    continue
                result = runner.logs.verify(target, raw)
                self.assertFalse(result["timing_usable"] or result["completed_sd_answer"])
                self.assertFalse(result.get("fast_timing_usable"))
                with self.assertRaisesRegex(ValueError, "answer guest on SD"):
                    self.invoke(target, output=raw, label=target + result["mode"])

    def test_fast_fault_before_valid_end_rejects_capture(self):
        raw = stream(fast_receipt())
        for name, value in ((b"denied=0", b"denied=1"), (b"restored=1", b"restored=0"),
                            (b"reopen=0", b"reopen=1"), (b"release=0", b"release=1")):
            bad = raw.replace(name, value, 1)
            self.assertNotEqual(raw, bad)
            with self.assertRaises(ValueError):
                self.invoke(FAST, output=bad, label=value.decode())
            record = json.loads((self.out / "capture.json").read_text())
            self.assertEqual((record["status"], record["state"]), ("failed", "unresolved"))
            self.assertFalse(record["automatic_restore"])


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.321

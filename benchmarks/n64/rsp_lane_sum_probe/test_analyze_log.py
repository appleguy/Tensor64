#!/usr/bin/env python3
"""Fail-closed log extraction tests for the RSP lane-sum probe (captured Ares log)."""
from pathlib import Path
import tempfile
import unittest

from analyze_log import analyze, expected_sequence

LOG = Path(__file__).with_name("ares_run.log")


class CaptureValidationTests(unittest.TestCase):
    def validate(self, text, passes):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.log"
            path.write_text(text)
            if passes:
                self.assertEqual(analyze(path)["samples"], 108)
            else:
                with self.assertRaises(ValueError):
                    analyze(path)

    def test_captured_ares(self):
        self.validate(LOG.read_text(), True)

    def test_sequence_length(self):
        self.assertEqual(len(list(expected_sequence(4))), 108)

    def test_registered_verdict_fields(self):
        r = analyze(LOG)
        self.assertIn("sig", r["paired_candidate_minus_baseline"])
        self.assertIn("registered_verdict", r["paired_candidate_minus_baseline"]["sig"])

    def test_corruptions_fail_closed(self):
        original = LOG.read_text()
        samples = [s for s in original.splitlines() if s.startswith("T64LSUM,SAMPLE,")]
        self.assertEqual(len(samples), 108)
        sig_sample = next(s for s in samples if ",variant=2," in s)
        base_sample = next(s for s in samples if ",variant=0," in s)
        self.validate(original.replace(samples[7] + "\n", "", 1), False)
        self.validate(original.replace(samples[7], samples[8], 1), False)
        self.validate(original.replace(samples[7] + "\n" + samples[8], samples[8] + "\n" + samples[7], 1), False)
        self.validate(original.replace("errors=0", "errors=1", 1), False)
        self.validate(original.replace("T64LSUM,DONE,ok=1", "T64LSUM,DONE,ok=0", 1), False)
        self.validate(original.replace("fixture_count=4", "fixture_count=3", 1), False)
        self.validate(original.replace("ROM_SHA256=", "ROM_SHA256=0", 1), False)
        self.validate(original.replace("hash=" + samples[7].split("hash=")[1][:8], "hash=00000000", 1), False)
        self.validate(original.replace(samples[7], samples[7] + "\n" + samples[7], 1), False)
        # one flipped nibble in the signature of a sig sample (device and oracle disagree) and a non-zero signature on a baseline sample
        sig = sig_sample.split("sig=")[1][:96]
        flipped = ("0" if sig[0] != "0" else "1") + sig[1:]
        self.validate(original.replace(sig_sample, sig_sample.replace(sig, flipped), 1), False)
        self.validate(original.replace(base_sample, base_sample.replace("sig=" + "0" * 96, "sig=1" + "0" * 95, 1), 1), False)


if __name__ == "__main__":
    unittest.main()

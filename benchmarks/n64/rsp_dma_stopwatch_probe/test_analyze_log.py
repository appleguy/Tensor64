#!/usr/bin/env python3
"""Fail-closed log extraction tests for the RSP DMA stopwatch."""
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
                self.assertEqual(analyze(path)["samples"], 240)
            else:
                with self.assertRaises(ValueError):
                    analyze(path)

    def test_captured_ares(self):
        self.validate(LOG.read_text(), True)

    def test_sequence_length(self):
        self.assertEqual(len(list(expected_sequence())), 240)

    def test_corruptions_fail_closed(self):
        original = LOG.read_text()
        samples = [s for s in original.splitlines() if s.startswith("T64RSP,SAMPLE,")]
        self.assertEqual(len(samples), 240)
        self.validate(original.replace(samples[7] + "\n", "", 1), False)
        self.validate(original.replace(samples[7], samples[8], 1), False)
        self.validate(original.replace(samples[7] + "\n" + samples[8],
                                       samples[8] + "\n" + samples[7], 1), False)
        self.validate(original.replace("errors=0", "errors=1", 1), False)
        self.validate(original.replace("dmabad=0", "dmabad=1", 1), False)
        self.validate(original.replace("T64RSP,DONE,ok=1", "T64RSP,DONE,ok=0", 1), False)
        self.validate(original.replace("fixture_count=4", "fixture_count=3", 1), False)
        self.validate(original.replace("ROM_SHA256=", "ROM_SHA256=0", 1), False)
        self.validate(original.replace("hash=" + samples[7].split("hash=")[1][:8],
                                       "hash=00000000", 1), False)
        self.validate(original.replace(samples[7], samples[7] + "\n" + samples[7], 1), False)


if __name__ == "__main__":
    unittest.main()

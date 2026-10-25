#!/usr/bin/env python3
"""Fail-closed tests for the weight-check probe log analyzer (reads the committed Ares log; never runs the emulator)."""
from pathlib import Path
import tempfile
import unittest

from analyze_log import analyze, predictions

LOG = Path(__file__).with_name("ares_run.log")


class AnalyzerTests(unittest.TestCase):
    def check(self, text, passes):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.log"
            path.write_text(text)
            if passes:
                return analyze(path)
            with self.assertRaises(ValueError):
                analyze(path)

    def test_committed_ares_log_matches_predictions(self):
        r = self.check(LOG.read_text(), True)
        self.assertEqual(r["cells"], 12)
        self.assertTrue(r["all_cells_match_prediction"])
        self.assertTrue(r["evidence"].startswith("ARES-EMU"))
        self.assertEqual(r["pack_lines"], 77)

    def test_prediction_table_shape(self):
        p = predictions()
        self.assertEqual(len(p), 12)
        self.assertEqual(p[("sig16", "M")]["undetected"], 1)  # the swap 16 B apart is the one predicted miss
        self.assertEqual(sum(v["undetected"] for v in p.values()), 1)
        self.assertEqual(p[("crc32", "U")]["packs"], 5)

    def test_corruptions_fail_closed(self):
        t = LOG.read_text()
        phase = [s for s in t.splitlines() if s.startswith("T64WC,PHASE,kind=sig16,phase=M")][0]
        pack = [s for s in t.splitlines() if s.startswith("T64WC,PACK,kind=crc32,phase=R,pack=1,read=1")][0]
        self.check(t.replace(phase, phase.replace("undetected=1", "undetected=0")), False)       # counter vs PACK lines
        self.check(t.replace(phase + "\n", "", 1), False)                                       # missing PHASE line
        self.check(t.replace("false_pos=0", "false_pos=1", 1), False)                           # PHASE vs PACK / prediction
        self.check(t.replace(pack, pack.replace("check_ok=0", "check_ok=1")), False)            # detection flipped
        self.check(t.replace("T64WC,DONE,ok=1", "T64WC,DONE,ok=0", 1), False)
        self.check(t.replace("ROM_SHA256=", "ROM_SHA256=0", 1), False)
        self.check(t.replace("pack_bytes=1378688", "pack_bytes=1378680", 1), False)
        self.check(t.replace("dma_timeouts=0", "dma_timeouts=1", 1), False)
        self.check(t.replace("slow_final_ok=1", "slow_final_ok=0", 1), False)
        self.check(t.replace(pack, pack + "\n" + pack), False)                                  # duplicate PACK line
        self.check(t.replace(pack, pack.replace("pi=5.4.15.0", "pi=5.5.15.1")), False)          # first read at slow timing
        rr = [s for s in t.splitlines() if s.startswith("T64WC,PACK,kind=crc32,phase=R,pack=1,read=2")][0]
        self.check(t.replace(rr, rr.replace("pi=5.5.15.1", "pi=5.4.15.0")), False)              # re-read still at fast timing

    def test_console_marker_changes_label_only(self):
        r = self.check("PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED\n" + LOG.read_text(), True)
        self.assertTrue(r["evidence"].startswith("PHYSICAL-CONSOLE-CAPTURE"))


if __name__ == "__main__":
    unittest.main()

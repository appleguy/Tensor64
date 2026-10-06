#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "benchmarks/n64/analyze_pi_research.py"
SPEC = importlib.util.spec_from_file_location("analyze_pi_research", MODULE_PATH)
ANALYZER = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(ANALYZER)


class PiResearchAnalysisTests(unittest.TestCase):
    def write(self, text: str) -> Path:
        tmp = tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt")
        tmp.write(text)
        tmp.close()
        self.addCleanup(Path(tmp.name).unlink, missing_ok=True)
        return Path(tmp.name)

    def test_raw_delta_wraps_u32(self):
        self.assertEqual(ANALYZER.raw_delta(0xFFFFFFF0, 0x10), 0x20)

    def test_revision2_keeps_alignment_sizes_separate(self):
        path = self.write(
            "META,schema=18,kind=pi_research,research_revision=2,scope=x\n"
            "PI_TRANSACTION_SCALE,bytes=8,match=1,raw_issue_counter=10,raw_end_counter=20\n"
            "PI_TRANSACTION_SCALE,bytes=16,match=1,raw_issue_counter=20,raw_end_counter=40\n"
            "PI_TRANSACTION_ALIGNMENT,bytes=32,source_mod_8=6,dst_mod_16=0,match=1,raw_issue_counter=100,raw_end_counter=120\n"
            "PI_TRANSACTION_ALIGNMENT,bytes=64,source_mod_8=6,dst_mod_16=0,match=1,raw_issue_counter=200,raw_end_counter=240\n"
        )
        result = ANALYZER.analyze(path)
        by_bytes = result["analysis"]["alignment"]["by_bytes"]
        self.assertEqual(by_bytes["32"]["src6_dst0"]["median"], 20.0)
        self.assertEqual(by_bytes["64"]["src6_dst0"]["median"], 40.0)

    def test_revision4_uses_mean_before_after_control(self):
        path = self.write(
            "META,schema=18,kind=pi_research,research_revision=4,scope=sc64_source_decode_64k\n"
            "PI_SOURCE_DECODE64K,mode=within_before,bytes=64,match=1,raw_issue_counter=0,raw_end_counter=100\n"
            "PI_SOURCE_DECODE64K,mode=ends_at_64k,bytes=64,match=1,raw_issue_counter=0,raw_end_counter=101\n"
            "PI_SOURCE_DECODE64K,mode=cross_half,bytes=64,match=1,raw_issue_counter=0,raw_end_counter=120\n"
            "PI_SOURCE_DECODE64K,mode=within_after,bytes=64,match=1,raw_issue_counter=0,raw_end_counter=102\n"
        )
        result = ANALYZER.analyze(path)
        modes = result["analysis"]["source_decode_64k_by_bytes"]["64"]
        self.assertEqual(modes["cross_half"]["delta_vs_mean_before_after"], 19.0)
        self.assertEqual(result["correctness"]["failure_count"], 0)

    def test_revision5_reports_target_against_peer_cells(self):
        path = self.write(
            "META,schema=18,kind=pi_research,research_revision=5,scope=transaction_alignment_repeat\n"
            "PI_TRANSACTION_ALIGNMENT,bytes=32,source_mod_8=0,dst_mod_16=0,match=1,raw_issue_counter=0,raw_end_counter=180\n"
            "PI_TRANSACTION_ALIGNMENT,bytes=32,source_mod_8=2,dst_mod_16=0,match=1,raw_issue_counter=0,raw_end_counter=182\n"
            "PI_TRANSACTION_ALIGNMENT,bytes=32,source_mod_8=6,dst_mod_16=0,match=1,raw_issue_counter=0,raw_end_counter=183\n"
        )
        result = ANALYZER.analyze(path)
        comparison = result["analysis"]["alignment_repeat"]["target_comparison"]
        self.assertEqual(comparison["target_median_ticks"], 183.0)
        self.assertEqual(comparison["peer_cell_median_of_medians_ticks"], 181.0)
        self.assertEqual(comparison["delta_ticks"], 2.0)


if __name__ == "__main__":
    unittest.main()

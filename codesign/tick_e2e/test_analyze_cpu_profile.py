#!/usr/bin/env python3
"""Unit tests for codesign/tick_e2e/analyze_cpu_profile.py."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from codesign.tick_e2e.analyze_cpu_profile import (
    SymbolResolver,
    aggregate_profile,
    parse_cpu_profile,
    parse_nm_output,
)


class TestAnalyzeCpuProfile(unittest.TestCase):
    def test_nm_parsing_and_resolution(self) -> None:
        nm_lines = [
            "80000188 T __intvectors_end",
            "80000400 T __text_start",
            "80000400 T _start",
            "80000480 T inthandler",
            "80000800 T inthandler_end",
            "80000800 00000070 T sqrtf",
            "80000870 000000e4 T lrintf",
            "80001000 00000200 T hot_fn",
            "80001300 T __text_end",
        ]
        syms, text_end = parse_nm_output(nm_lines)
        self.assertEqual(text_end, 0x80001300)
        names = [s.name for s in syms]
        self.assertNotIn("inthandler_end", names)
        self.assertNotIn("__text_start", names)
        self.assertNotIn("__text_end", names)
        self.assertIn("_start", names)
        self.assertIn("sqrtf", names)

        r = SymbolResolver(syms, text_end)
        self.assertEqual(r.resolve(0xFFFFFFFF80000810), ("sqrtf", 0x80000800))
        self.assertEqual(r.resolve(0xFFFFFFFFA0000880), ("lrintf", 0x80000870))
        self.assertEqual(r.resolve(0xFFFFFFFF80000490), ("inthandler", 0x80000480))
        self.assertEqual(r.resolve(0xFFFFFFFF80001250), ("<gap_after:hot_fn>", None))
        self.assertEqual(r.resolve(0xFFFFFFFFBFC00010), ("<pif_boot_rom>", None))
        self.assertEqual(r.resolve(0xFFFFFFFFA4000100), ("<ipl3_dmem_boot>", None))
        self.assertEqual(r.resolve(0xFFFFFFFF80001300), ("<after_text>", None))

    def test_tsv_parse_and_aggregate(self) -> None:
        tsv = (
            "# total_cpu_cycles\t93750000\n"
            "# sample_period_cycles\t1000\n"
            "# total_samples\t100\n"
            "# clock_hz\t93750000\n"
            "pc\tsamples\test_cycles\n"
            "ffffffff80001010\t75\t75000\n"
            "ffffffff80000880\t25\t25000\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cpu.tsv"
            p.write_text(tsv, encoding="utf-8")
            prof = parse_cpu_profile(p)
        syms, text_end = parse_nm_output(
            [
                "80000870 000000e4 T lrintf",
                "80001000 00000200 T hot_fn",
                "80001200 T __text_end",
            ]
        )
        summary = aggregate_profile(prof, SymbolResolver(syms, text_end), tokens=4.0)
        self.assertAlmostEqual(summary["total_ms"], 1000.0, places=3)
        self.assertAlmostEqual(summary["ms_per_token"], 250.0, places=3)
        top = summary["functions"][0]
        self.assertEqual(top["function"], "hot_fn")
        self.assertAlmostEqual(top["share"], 0.75, places=6)
        self.assertAlmostEqual(top["ms"], 750.0, places=3)
        self.assertAlmostEqual(top["ms_per_token"], 187.5, places=3)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Deterministic checks for analyze_log.py (no ROM, no console)."""
import tempfile
import unittest
from pathlib import Path

from analyze_log import analyze, markdown

LOG = """T64CPU,START,build=deadbeef,ticks_per_sec=46875000,reps=3,pi_bytes=524288,sp_dma_bytes=2048
T64CPU,ROW,id=0,name=idle,bytes=0,desc=spin
T64CPU,ROW,id=1,name=ld_cold,bytes=65536,desc=cold LD
{samples}T64CPU,DONE,ok=1,fail=0,conflict_bad=0
"""


def sample(row, cond, rep, nbytes, ticks, pi_end=0, pid=0, spd=0, ok=1):
    return (f"T64CPU,S,row={row},cond={cond},rep={rep},bytes={nbytes},ticks={ticks},ok={ok},pi_busy_end={pi_end},"
            f"pi_dram_delta={pid},sp_dmas={spd},sp_ok=1,pi_data_ok=1,conflict=0\n")


class AnalyzeTest(unittest.TestCase):
    def test_rates_and_slowdown(self):
        s = ""
        for rep, t in enumerate((93750, 93800, 93700)):
            s += sample("idle", "sp", rep, 0, t, spd=200)
        for rep, t in enumerate((100000, 90000, 95000)):
            s += sample("ld_cold", "solo", rep, 65536, t)
        for rep, t in enumerate((110000, 100000, 104500)):
            s += sample("ld_cold", "pisp", rep, 65536, t, pi_end=1, pid=10000, spd=100)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "log.txt"
            p.write_text(LOG.format(samples=s))
            res = analyze(p, "EMU")
        by = {(e["row"], e["cond"]): e for e in res["table"]}
        solo = by[("ld_cold", "solo")]
        self.assertEqual(solo["ticks_median"], 95000)
        self.assertAlmostEqual(solo["mbps_median"], 65536 * 46875000 / 95000 / 1e6)
        pisp = by[("ld_cold", "pisp")]
        self.assertAlmostEqual(pisp["cpu_time_vs_solo"], 104500 / 95000)
        self.assertTrue(pisp["pi_busy_whole_window"])
        self.assertAlmostEqual(pisp["sp_window_mbps_median"], 100 * 2048 * 46875000 / 104500 / 1e6)
        self.assertIsNone(by[("idle", "sp")]["mbps_median"])
        self.assertEqual(res["done"], {"ok": 1, "fail": 0, "conflict_bad": 0})
        self.assertIn("| ld_cold | 65536 |", markdown(res, "EMU"))

    def test_bad_data_flagged(self):
        s = sample("ld_cold", "solo", 0, 65536, 95000, ok=0)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "log.txt"
            p.write_text(LOG.format(samples=s))
            res = analyze(p, "PHYS")
        self.assertFalse(res["table"][0]["data_ok"])
        self.assertIn("DATA BAD", markdown(res, "PHYS"))


if __name__ == "__main__":
    unittest.main()

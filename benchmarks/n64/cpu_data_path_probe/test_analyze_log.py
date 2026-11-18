#!/usr/bin/env python3
"""Deterministic checks for analyze_log.py (no ROM, no console)."""
import tempfile
import unittest
from pathlib import Path

from analyze_log import analyze, markdown

LOG = """T64CPU,START,build=deadbeef,ticks_per_sec=46875000,reps=3,pi_bytes=524288,sp_dma_bytes=2048
T64CPU,ROW,id=0,name=idle,bytes=0,desc=spin
T64CPU,ROW,id=1,name=ld_cold,bytes=65536,desc=cold LD
{samples}T64CPU,DONE,ok=1,fail=0,conflict_bad=0,expected_invalid=0
"""


def sample(row, cond, rep, nbytes, ticks, pi_end=0, pid=0, spd=0, ok=1, spok=1,
           sp_compute_iters=0, expected_invalid=0, invalid_reason="none"):
    return (f"T64CPU,S,row={row},cond={cond},rep={rep},bytes={nbytes},ticks={ticks},ok={ok},pi_busy_end={pi_end},"
            f"pi_dram_delta={pid},sp_dmas={spd},sp_compute_iters={sp_compute_iters},sp_ok={spok},pi_data_ok=1,"
            f"conflict=0,expected_invalid={expected_invalid},invalid_reason={invalid_reason}\n")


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
        self.assertEqual(res["done"], {"ok": 1, "fail": 0, "conflict_bad": 0, "expected_invalid": 0})
        self.assertIn("| ld_cold | 65536 |", markdown(res, "EMU"))

    def test_bad_data_flagged(self):
        s = sample("ld_cold", "solo", 0, 65536, 95000, ok=0)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "log.txt"
            p.write_text(LOG.format(samples=s))
            res = analyze(p, "PHYS")
        self.assertFalse(res["table"][0]["data_ok"])
        self.assertIn("DATA BAD", markdown(res, "PHYS"))

    def test_expected_invalid_and_compute_only_no_dma(self):
        s = sample("dmem_lw", "sp", 0, 16384, 95000, spd=30, ok=0,
                   expected_invalid=1, invalid_reason="sp_dmem")
        s += "".join(sample("ld_cold", "sp_compute", rep, 65536, 100000,
                            spd=0, spok=1, sp_compute_iters=1000 + rep)
                      for rep in range(3))
        log = LOG.format(samples=s).replace(
            "T64CPU,DONE,ok=1,fail=0,conflict_bad=0,expected_invalid=0",
            "T64CPU,DONE,ok=1,fail=0,conflict_bad=0,expected_invalid=1")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "log.txt"
            p.write_text(log)
            res = analyze(p, "PHYS")
        by = {(e["row"], e["cond"]): e for e in res["table"]}
        invalid = by[("dmem_lw", "sp")]
        self.assertTrue(invalid["expected_invalid"])
        self.assertEqual(invalid["expected_invalid_reason"], "sp_dmem")
        self.assertIn("EXPECTED INVALID: sp_dmem", markdown(res, "PHYS"))
        compute = by[("ld_cold", "sp_compute")]
        self.assertTrue(compute["sp_active_whole_window"])
        self.assertTrue(compute["sp_dma_zero"])
        self.assertEqual(compute["sp_compute_iters_median"], 1001)
        self.assertIsNone(compute["sp_window_mbps_median"])
        self.assertIn("SP active; no DMA", markdown(res, "PHYS"))
        self.assertEqual(res["expected_invalid_count"], 1)


class PriceTest(unittest.TestCase):
    def test_phys_replaces_emu_but_emu_never_replaces_phys(self):
        import json
        from price_cpu_roles import load_rates, roles
        table = [{"row": r, "cond": "solo", "mbps_median": v} for r, v in
                 (("ld_line", 99.0), ("cde_sd", 50.0), ("sd_alloc", 20.0), ("dmem_sw", 60.0), ("dmem_lw", 10.0), ("cart_lw", 2.0))]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.json"
            table += [{"row": "ld_line", "cond": "pisp", "mbps_median": 70.0, "expected_invalid": False},
                      {"row": "cde_sd", "cond": "pisp", "mbps_median": 30.0, "expected_invalid": False},
                      {"row": "idle", "cond": "sp", "mbps_median": None, "sp_window_mbps_median": 360.0},
                      {"row": "idle", "cond": "pisp", "mbps_median": None, "sp_window_mbps_median": 330.0},
                      {"row": "ld_line", "cond": "pisp", "mbps_median": 70.0, "sp_window_mbps_median": 150.0}]
            p.write_text(json.dumps({"table": table}))
            emu = load_rates(p, None)
            phys = load_rates(None, p)
            pisp = load_rates(None, p, "pisp")
        self.assertEqual(emu["read"], (34.7, "MEASURED-PHYS", emu["read"][2]))
        self.assertEqual(emu["write_cde"][:2], (50.0, "EMU"))
        self.assertEqual(phys["read"][:2], (99.0, "MEASURED-PHYS"))
        self.assertEqual(len(roles(phys, 1.0, "solo")), 8)
        self.assertEqual(phys["sp_dma_2k"][0], 360.0)
        self.assertEqual((pisp["read"][0], pisp["write_cde"][0], pisp["sp_dma_2k"][0]), (70.0, 30.0, 150.0))
        self.assertEqual(pisp["dmem_write"][0], 60.0)  # DMEM and cart rows stay solo: invalid under DMA


if __name__ == "__main__":
    unittest.main()

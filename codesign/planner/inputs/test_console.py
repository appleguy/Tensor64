"""The shared console prices load in the planner and give back the 260M totals they came from. t64-kernels, Opus 5.6"""
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "whole_token"))
M = json.loads((HERE / "console.json").read_text())


class Console(unittest.TestCase):
    def test_every_price_has_a_source_and_unit(self):
        for table in ("unit_prices", "events"):
            for name, row in M[table].items():
                with self.subTest(name):
                    self.assertGreater(row["us"], 0)
                    self.assertTrue(row["per"] and row["source"])
                    self.assertIn(row["standing"], ("console", "emulator", "by subtraction", "formula"))

    def test_no_model_in_a_name(self):
        def names(x):
            if isinstance(x, dict):
                for key, value in x.items():
                    yield key
                    yield from names(value)
        for name in names(M):
            for model in ("260m", "v6", "haidass", "gpt"):
                self.assertNotIn(model, name.lower())

    def test_planner_reads_it(self):
        from prices import BuildPrices
        got = BuildPrices(dict(build=M["build"], sd_clock_mhz=133, stages=[]), M)
        self.assertEqual(got.pi["default"].cpu_us, 35)
        self.assertEqual(got.sd["default"].fixed_us, 289.5)
        self.assertEqual(got.bank["clock_mhz"], 133)

    def test_work_beside_transfers_names_timed_pieces(self):
        sys.path.insert(0, str(HERE.parent.parent / "frontend"))
        from beside import shares
        pieces = json.loads((HERE / M["beside"]["table"]).read_text())
        for column in pieces["added"].values():
            for name, row in M["unit_prices"].items():
                if "beside" in row:
                    added = shares(row["beside"]["like"], column)
                    self.assertTrue(0 <= added["bus"] < added["both"] < 1.2, name)
                    self.assertLess(added["rsp"], added["both"], name)

    def test_gives_back_measured_totals(self):
        us = {name: row["us"] for name, row in M["unit_prices"].items()}
        for name, count, total in (("router", 36 * 512, 7490), ("activation, exact", 384, 1225), ("attention math, each position", 512, 950),
                                   ("attention math, each earlier position", 512, 339), ("norms, additions and mixing", 512, 1618), ("rest of a layer, each position", 512, 472),
                                   ("clear a result slot", 64, 3.22), ("activation on the RSP", 384, 73.872)):
            self.assertAlmostEqual(us[name] * count, total, places=6, msg=name)


if __name__ == "__main__":
    unittest.main()

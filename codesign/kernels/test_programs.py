import unittest

import formula
import programs


class Programs(unittest.TestCase):
    def test_every_program_fits(self):
        for name, row in programs.table().items():
            with self.subTest(name):
                self.assertTrue(0 < row["code"] <= programs.IMEM and row["code"] % 8 == 0)
                self.assertTrue(0 < programs.built(name)["bytes"] <= programs.DMEM)

    def test_load_time_agrees_with_the_console(self):
        first = (1294 * programs.load("q4 single")[0] + 1181 * programs.load("q4 pair")[0]) / 2475
        self.assertAlmostEqual(first, 1849641 / 2475 / 46.875, delta=.9)
        self.assertAlmostEqual(programs.load("q4 single")[0], 42093 / 54 / 46.875, delta=.9)

    def test_attach_wants_every_job(self):
        work = dict(jobs={"gate": dict(most=1)})
        self.assertEqual(programs.attach(work, {"gate": "q8 matrix"})["jobs"]["gate"]["code_bytes"], 2272)
        with self.assertRaises(ValueError):
            programs.attach(work, {})

    def test_layouts_trade_bytes_for_time(self):
        rows = programs.matrix_layouts(384, 512, 8, 4)
        self.assertGreater(len(rows), 2)
        for a, b in zip(rows, rows[1:]):
            self.assertTrue(a["bytes"] < b["bytes"] <= programs.DMEM and a["us"] > b["us"])
        self.assertAlmostEqual(rows[-1]["us"], formula.matrix(384, 512, 8, 4)[0], places=1)


if __name__ == "__main__":
    unittest.main()

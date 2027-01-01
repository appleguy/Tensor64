import re
import unittest

import costs
import formula


class Formula(unittest.TestCase):
    def test_matrices_match_every_library_row(self):
        """Two rows set the rates; the other whole-matrix rows, up to 16 positions, must follow within 3%."""
        seen = 0
        for name in costs.table():
            if m := re.fullmatch(r"q8 matrix (\d+)x(\d+), (\d+) positions", name):
                rows, columns, positions = map(int, m.groups())
                groups = [3] * (positions // 3) + [positions % 3] * (positions % 3 > 0)
                bring, each = formula.matrix_rates()
                us = sum(rows * columns * (bring + n * each) / 1000 for n in groups)
                self.assertLess(abs(us / costs.cost(name)[0] - 1), .03, name)
                seen += 1
        self.assertGreaterEqual(seen, 20)

    def test_more_positions_a_load_never_cost_more_each(self):
        each = [formula.matrix(576, 576, 6, n)[0] / n for n in (1, 2, 4, 8, 16)]
        self.assertEqual(each, sorted(each, reverse=True))

    def test_plan_fits_data_memory(self):
        for shape in ((576, 1584), (1584, 576), (64, 576), (1152, 576)):
            plan = formula.matrix(*shape, 6, 16)[1]
            self.assertLessEqual(2 * plan["input_slice"] * plan["positions_held"] + 4 * plan["rows_a_tile"] * plan["positions_held"], formula.ROOM)

    def test_unknown_is_none(self):
        self.assertIsNone(formula.price("top 4 of 36"))


if __name__ == "__main__":
    unittest.main()

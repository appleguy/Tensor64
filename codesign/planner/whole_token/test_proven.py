import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ortools.sat.python import cp_model

import proven


def knapsack():
    model = cp_model.CpModel()
    take = [model.new_bool_var(f"x{i}") for i in range(20)]
    model.add(sum((7 * i % 11 + 3) * x for i, x in enumerate(take)) <= 40)
    model.maximize(sum((5 * i % 13 + 1) * x for i, x in enumerate(take)))
    return model, take


class Proven(unittest.TestCase):
    def setUp(self):
        proven.RUNS.clear()

    def test_no_limit_by_default_and_a_proof_is_reported(self):
        model, _ = knapsack()
        solver, status = proven.solve(model, "knapsack")
        self.assertEqual(status, cp_model.OPTIMAL)
        self.assertEqual((proven.RUNS[0]["limit"], proven.RUNS[0]["proven"]), (None, True))
        self.assertEqual(proven.RUNS[0]["best"], proven.RUNS[0]["bound"])

    def test_a_stopped_solve_says_so(self):
        proven.RUNS.append(dict(name="big", status="FEASIBLE", seconds=3, limit=3, proven=False, best=10., bound=7.))
        self.assertIn("stopped early: big", proven.report()[1])

    def test_state_is_saved_and_used_again(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder, mock.patch.dict(os.environ, T64_SOLVE_STATE=folder):
            model, _ = knapsack()
            first, _ = proven.solve(model, "knap sack")
            saved = json.loads((Path(folder) / "knap-sack.json").read_text())
            self.assertEqual(saved["objective"], first.objective_value)
            again, _ = knapsack()
            second, _ = proven.solve(again, "knap sack")
            self.assertEqual(len(again.proto.solution_hint.vars), 20)
            self.assertEqual(second.objective_value, first.objective_value)


if __name__ == "__main__":
    unittest.main()

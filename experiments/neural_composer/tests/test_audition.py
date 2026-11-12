"""Deterministic planner audition, no torch, GPU, console, or network."""
from __future__ import annotations

import json
import unittest

from experiments.neural_composer import audition


class AuditionTests(unittest.TestCase):
    def test_ranking_deterministic_on_four_seed_subset(self):
        first = audition.run_audition(seeds=[0, 1, 2, 3], bars=[32])
        second = audition.run_audition(seeds=[0, 1, 2, 3], bars=[32])
        self.assertEqual(json.dumps(first, sort_keys=True),
                         json.dumps(second, sort_keys=True))
        self.assertEqual(first["ranking"], second["ranking"])
        self.assertEqual(sorted(first["ranking"]["32"]), [0, 1, 2, 3])
        ranks = [r["rank"] for r in first["results"]]
        self.assertEqual(sorted(ranks), [1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()

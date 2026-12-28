import unittest
from statistics import median
from types import SimpleNamespace

from .v8_native_buffers import Call
from .v8_native_factorial import BoundaryChain, effects, rates, treatment
from .v8_native_rdram import Policy
from .v8_sd_profile import HZ


class FactorialTests(unittest.TestCase):
    def test_restricted_preserves_cache_shape_and_singletons(self):
        q = SimpleNamespace(phase="prefill", item="q", jobs=23)
        self.assertTrue(treatment(q, 241, 224, "restricted"))
        self.assertFalse(treatment(q, 241, 64, "restricted"))
        self.assertFalse(treatment(q, 45, 224, "restricted"))
        q.item = "k"
        self.assertFalse(treatment(q, 241, 224, "restricted"))
        self.assertTrue(treatment(q, 15, 400, "shape"))
        q.item, q.jobs = "o", 1
        self.assertFalse(treatment(q, 241, 224, "shape"))
        q.phase, q.jobs = "decode1", 23
        self.assertFalse(treatment(q, 241, 224, "shape"))

    def test_matched_clock_difference_is_priced_once(self):
        groups = [{"s": s, "w": w, "r": w+1} for s, w in
                  ((120, 100), (130, 60), (140, 110), (150, 100))]
        clocks, _ = rates({"hz": HZ, "groups": groups})
        self.assertEqual(clocks["scalar"]-clocks["whole"], median(g["s"]-g["w"] for g in groups))

    def test_interaction_reconciles_combined_and_isolated(self):
        from .v8_native_factorial import PHASES

        grid = {}
        for t in ("serial", "chain"):
            for r in ("none", "pin"):
                for w in ("scalar", "whole"):
                    partial = 100-10*(t=="chain")-5*(r=="pin")-7*(w=="whole")
                    partial += 3*(t=="chain" and r=="pin")
                    grid[f"{t}/{r}/{w}"] = {
                        p: {"seconds": {"partial": partial}} for p in (*PHASES, "all")}
        terms = effects(grid, "pin")["all"]
        self.assertEqual(terms["chain_residency"], -3)
        self.assertEqual(sum(v for k, v in terms.items() if k != "combined"), terms["combined"])

    def test_pair_major_disables_interior_row_probe(self):
        detail = dict(publish_cache=2, fast_arm=3, pi_issue=2, pi_wait=150,
                      fast_restore=3, tag_release=2)
        costs = ((5, 10, sum(detail.values()), 150),)
        calls = (Call(0, 1, 25, 128, 1600, "", costs), Call(1, 26, 25, 128, 1600, "within", costs))
        for whole, expected in (({0}, 0), (set(), 1)):
            a = BoundaryChain(calls, {25: [{"charges": {"fast": detail}}]}, {}, 2, 0,
                              Policy(check=1, reserve=1), whole_calls=whole)
            result = a.run()
            self.assertEqual(result["sd_checks"], expected)
            self.assertEqual(result["pi_commands"], 2)
            self.assertEqual(bool(result["pi_math_overlap"]), bool(expected))

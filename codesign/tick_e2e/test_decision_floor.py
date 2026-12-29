"""Tests for the serial-epoch resource relaxation."""
from fractions import Fraction
import unittest

from codesign.tick_e2e.decision_floor import EpochDemand, decision_floor


class DecisionFloorTest(unittest.TestCase):
    def test_overlapping_resources_across_serial_epochs(self):
        rates = {"pi": Fraction(4), "sd": Fraction(2)}
        body = EpochDemand("body", {"pi": 13, "sd": 9})
        head = EpochDemand("head", {"pi": 7, "sd": 0})
        elapsed, parts = decision_floor([body, head], rates)
        self.assertEqual(elapsed, Fraction(25, 4))
        self.assertEqual(parts[0].services, {"pi": Fraction(13, 4), "sd": Fraction(9, 2)})
        self.assertEqual(parts[1].elapsed, Fraction(7, 4))
        merged, _ = decision_floor([EpochDemand("whole", {"pi": 20, "sd": 9})], rates)
        self.assertEqual(merged, 5)

    def test_chain_and_price_change(self):
        body = EpochDemand("body", {"pi": 9}, Fraction(2))
        self.assertEqual(decision_floor([body], {"pi": Fraction(6)})[0], 2)
        self.assertEqual(decision_floor([body], {"pi": Fraction(3)})[0], 3)

    def test_exact_empty_and_reject_invalid_work(self):
        self.assertEqual(decision_floor([], {}), (Fraction(0), ()))
        with self.assertRaisesRegex(ValueError, "positive upper rate"):
            decision_floor([EpochDemand("head", {"pi": 1})], {})
        with self.assertRaisesRegex(ValueError, "negative pi work"):
            decision_floor([EpochDemand("head", {"pi": -1})], {})
        with self.assertRaisesRegex(ValueError, "negative chain"):
            decision_floor([EpochDemand("head", {}, Fraction(-1))], {})


if __name__ == "__main__":
    unittest.main()

import math
import unittest

from xkd_mapping import prefix_marginalize


class PrefixMarginalizeTest(unittest.TestCase):
    def test_prefix_targets_and_preserves_unconditional_mass(self):
        result = prefix_marginalize(
            candidate_paths=[(1, 2), (1, 3), (4,)],
            probabilities=(0.5, 0.2, 0.1),
            observed_path=(1, 2),
            offset=1,
        )
        self.assertEqual(result.ids, (2, 3))
        self.assertAlmostEqual(result.probs[0], 5 / 7)
        self.assertAlmostEqual(result.probs[1], 2 / 7)
        self.assertAlmostEqual(result.transferred_mass, 0.7)
        self.assertAlmostEqual(result.listed_mass, 0.8)
        self.assertAlmostEqual(result.entropy_nats, -(5/7)*math.log(5/7)-(2/7)*math.log(2/7))

    def test_offset_zero_aggregates_first_student_token(self):
        result = prefix_marginalize(
            candidate_paths=((1, 2), (1,), (4, 5)),
            probabilities=(0.4, 0.3, 0.2),
            observed_path=(1, 2),
            offset=0,
        )
        self.assertEqual(result.ids, (1, 4))
        self.assertAlmostEqual(result.probs[0], 7/9)
        self.assertAlmostEqual(result.probs[1], 2/9)
        self.assertAlmostEqual(result.transferred_mass, 0.9)

    def test_no_compatible_continuation_is_empty(self):
        result = prefix_marginalize(((4, 5),), (0.6,), (1, 2), 1)
        self.assertEqual(result.ids, ())
        self.assertEqual(result.transferred_mass, 0.0)
        self.assertEqual(result.listed_mass, 0.6)

    def test_invalid_probability_rejected(self):
        with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
            prefix_marginalize(((1,),), (float("nan"),), (1,), 0)


if __name__ == "__main__":
    unittest.main()

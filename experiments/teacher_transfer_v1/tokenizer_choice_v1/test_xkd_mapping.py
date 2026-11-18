import math
import unittest

from xkd_mapping import prefix_marginalize
import measure_xkd_top32 as m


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



class PairedMassTest(unittest.TestCase):
    def test_legacy_rounding_uses_independent_tail_only_within_envelope(self):
        rounded = (0.75002, 0.25001)
        adjusted = m.rounded_mass_sensitivity(rounded, 0.0)
        self.assertAlmostEqual(sum(adjusted), 1.0)
        self.assertAlmostEqual(adjusted[0] / adjusted[1], rounded[0] / rounded[1])
        adjusted = m.rounded_mass_sensitivity((0.7, 0.28), 0.02)
        self.assertAlmostEqual(sum(adjusted), 0.98)
        with self.assertRaisesRegex(ValueError, "do not intersect"):
            m.rounded_mass_sensitivity((0.7, 0.28), 0.1)

    def test_distinguishes_tail_route_and_keep_losses(self):
        parts = m.mass_partition(0.58, 0.64, 0.98)
        for actual, wanted in zip(parts, (0.58, 0.06, 0.34, 0.02)):
            self.assertAlmostEqual(actual, wanted)
        self.assertAlmostEqual(sum(parts), 1.0)
        with self.assertRaises(ValueError):
            m.mass_partition(0.63, 0.60, 0.98)
        with self.assertRaises(ValueError):
            m.mass_partition(0.63, 0.64, 1.01)

    def test_pairs_same_slots_instead_of_averaging_different_supports(self):
        a = m.mass_partition(0.6, 0.7, 0.9)
        b = m.mass_partition(0.5, 0.6, 0.9)
        c = m.mass_partition(0.4, 0.5, 0.9)
        base = {"boundary": {1: a, 4: b}}
        prefix = {"boundary": {1: a, 5: b}, "interior": {2: c}}
        self.assertEqual(m.paired_partition(base, prefix), {
            "shared_baseline": [a], "shared_prefix": [a], "baseline_only": [b],
            "prefix_only_boundary": [b], "prefix_only_interior": [c],
        })
        with self.assertRaises(ValueError):
            m.paired_partition(base, {"interior": {4: c}})
        with self.assertRaises(ValueError):
            m.put_mass(base, "boundary", 4, c)


class EncodedPathsEosCacheTest(unittest.TestCase):
    def test_eot_result_does_not_depend_on_call_order(self):
        class Tok:
            def encode(self, *a, **k):
                raise AssertionError('EOT must not be encoded')
        eot = next(iter(m.EOT))
        for order in ((False, True), (True, False)):
            path = m.encoded_paths(Tok(), lambda tid: (b'', eot), 4)
            got = {a: path(1, a) for a in order}
            self.assertEqual(got[False], ())
            self.assertEqual(got[True], (m.STUDENT_EOS,))

if __name__ == "__main__":
    unittest.main()

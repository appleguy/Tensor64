import unittest

from .v6_joint_design import encode_bundle, miss_envelope, pareto, sd_price


class JointDesignTest(unittest.TestCase):
    def test_miss_envelope_keeps_pins_and_supports_independent_mixture(self):
        histogram = [0, 0, 0, 6, 6]  # one token, half the layers have a hit
        self.assertEqual(miss_envelope(histogram, 1, 4), (42, 42))
        self.assertEqual(miss_envelope(histogram, 1, 1), (6, 12))
        self.assertEqual(miss_envelope(histogram, 1, 1.5), (12, 18))

    def test_prefetch_moves_demand_and_charges_waste_once(self):
        kwargs = dict(demand_bytes=800_000, sd_mb_s=10, body_ms=40,
                      expert_ms=30, tail_ms=10, target_ms=100)
        cold = sd_price(**kwargs)
        assisted = sd_price(**kwargs, prefetch_bytes=400_000, useful_fraction=.75)
        self.assertEqual(cold["bound_ms"], 130)
        self.assertEqual(assisted["early_useful_bytes"], 300_000)
        self.assertEqual(assisted["bytes"], 900_000)
        self.assertEqual(assisted["bound_ms"], 100)

    def test_packed_size_keeps_scales_metadata_and_sd_rounding(self):
        self.assertEqual(encode_bundle(8), (1_253_376, 1_253_376))
        self.assertEqual(encode_bundle(6), (958_720, 958_976))
        self.assertEqual(encode_bundle(4), (663_808, 664_064))

    def test_pareto_preserves_tradeoffs_and_rejects_over_target(self):
        rows = [dict(k=k, rows=rows, expert_bits=bits, targets={1200: {"bound": bound}})
                for k, rows, bits, bound in [(1, 8192, 6, 1180), (1, 4096, 8, 1190),
                                            (1, 4096, 6, 1100), (2, 8192, 6, 1300)]]
        self.assertEqual(pareto(rows, 1200, lambda x: x["bound"]), [(1, 8192, 6), (1, 4096, 8)])


if __name__ == "__main__":
    unittest.main()

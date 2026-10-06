from __future__ import annotations

import unittest

from f2_numeric_coverage import IMPLEMENTED_CONTRACTS, REQUIRED_CONTRACTS, numeric_coverage


class F2NumericCoverageTests(unittest.TestCase):
    def test_current_coverage_fails_closed(self):
        coverage = numeric_coverage()
        self.assertEqual(coverage["required_count"], 16)
        self.assertEqual(coverage["implemented_count"], 16)
        self.assertTrue(coverage["candidate_exact_ready"])
        self.assertNotIn("proposal_tanh_lut", coverage["missing"])
        self.assertNotIn("kv_int8_quantization", coverage["missing"])
        self.assertNotIn("attention_score_q8_8", coverage["missing"])
        self.assertNotIn("softmax_exp_q15_lut", coverage["missing"])
        self.assertNotIn("norm_requantization", coverage["missing"])
        self.assertNotIn("residual_alignment_saturation", coverage["missing"])
        self.assertNotIn("output_head_target_numerics", coverage["missing"])
        self.assertNotIn("dense_fake_quant_model_integration", coverage["missing"])

    def test_complete_coverage_is_candidate_exact_ready(self):
        coverage = numeric_coverage(REQUIRED_CONTRACTS)
        self.assertTrue(coverage["candidate_exact_ready"])
        self.assertEqual(coverage["missing"], [])

    def test_unknown_contract_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown F2 numeric contracts"):
            numeric_coverage((*IMPLEMENTED_CONTRACTS, "invented_contract"))


if __name__ == "__main__":
    unittest.main()

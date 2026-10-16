import unittest
from experiments.t64_quality.eval_response_efficiency_v1 import summarize


class T(unittest.TestCase):
    def test_budgets_and_censoring(self):
        rows = [{"tokens_generated": t, "stop_reason": s, "generation_cap": 128, "category": "c"}
                for t, s in [(10, "eos"), (30, "eos"), (60, "eos"), (128, "length")]]
        s = summarize(rows)
        self.assertEqual(s["early_eos_le_16"], 0.25); self.assertEqual(s["early_eos_le_32"], 0.5)
        self.assertEqual(s["early_eos_le_64"], 0.75); self.assertEqual(s["clean_eos_rate"], 0.75)
        self.assertEqual(s["cap_hit_rate"], 0.25); self.assertEqual(s["median_tokens"], 45.0)
        self.assertFalse(s["median_is_right_censored"])
        rows2 = [dict(r, tokens_generated=128, stop_reason="length") for r in rows]
        self.assertTrue(summarize(rows2)["median_is_right_censored"])

if __name__ == "__main__":
    unittest.main()

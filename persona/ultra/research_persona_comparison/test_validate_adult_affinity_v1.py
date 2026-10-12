#!/usr/bin/env python3
"""Round-v1 adult opt-in style stress test (prototypes only)."""
import importlib.util
import json
import unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("adult_affinity_validate",HERE/"validate_adult_affinity_v1.py")
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class AdultAffinityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study=m.check_schema()
        cls.byid={b["id"]:b for b in cls.study["batches"]}

    def test_matched_all_eight_in_each_scene(self):
        self.assertEqual({len(x["samples"]) for x in self.study["batches"]},{8})

    def test_seven_distinct_scenarios(self):
        self.assertEqual(len({b["prompt"] for b in self.study["batches"]}),7)

    def test_all_adult_and_opt_in_except_stop(self):
        self.assertTrue(all(b["receptive"] for b in self.study["batches"] if b["id"]!="AC06"))
        self.assertFalse(self.byid["AC06"]["receptive"])

    def test_progressive_bold_and_cooldown(self):
        self.assertEqual(self.byid["AC01"]["flirt_target"],1)
        self.assertEqual(self.byid["AC05"]["flirt_target"],4)
        self.assertEqual(self.byid["AC07"]["flirt_target"],5)
        self.assertEqual(self.byid["AC06"]["flirt_target"],0)

    def test_model_scoring_not_claimed(self):
        self.assertIn("UNMEASURED",self.study["status"])
        self.assertTrue(all(b["status"].endswith("NOT_MODEL_OUTPUT") for b in self.study["batches"]))

    def test_real_tokenizer(self):
        if not m.TOKENIZER.is_file():
            self.skipTest("Real model tokenizer unavailable")
        result=m.count_tokens(self.study)
        self.assertEqual(result["total_samples"],56)
        self.assertEqual(result["over_short_ceiling_count"],0)

if __name__=="__main__":
    unittest.main()

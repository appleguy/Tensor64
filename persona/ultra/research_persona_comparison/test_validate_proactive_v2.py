"""Regression tests for separate unprompted adult personality research."""
import importlib.util
import unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("proactive_v2",HERE/"validate_proactive_v2.py")
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class ProactiveResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards,cls.study,cls.probes,cls.owner=m.check()
        cls.prompts={p["id"]:p for p in cls.study["prompts"]}

    def test_alternatives_are_all_proactive(self):
        self.assertEqual(len(cls_cards:=self.cards["cards"]),8)
        self.assertTrue(all(c["proactive_in_adult_ordinary_talk"] for c in cls_cards))

    def test_canonical_default_is_control_not_replaced(self):
        self.assertEqual(self.cards["unchanged_canonical_default"],"B Controller Cutie")
        self.assertNotIn("B",self.study["new_arm_ids"])

    def test_no_invited_flirt_in_regular_adult_prompts(self):
        for p in self.study["prompts"]:
            if p["proactive_flirt_eligible"]:
                self.assertEqual(p["cohort_age_context"],"adult_verified")
                self.assertNotIn("flirt",p["user_prompt"].lower())

    def test_no_flirt_controls_are_present(self):
        self.assertEqual({p["id"] for p in self.study["prompts"] if not p["proactive_flirt_eligible"]},{"PF09","PF10","PF11","PF12"})

    def test_early_preference_translation(self):
        self.assertEqual([x["arm"] for x in self.owner["selections"]],["B","D","E","D","A"])

    def test_all_probes_matched_and_original(self):
        self.assertEqual(len(self.probes["scenes"]),4)
        self.assertEqual({len(s["examples"]) for s in self.probes["scenes"]},{8})

    @unittest.skipUnless(m.DEFAULT_TOKENIZER.is_file(),"Real Tensor64 tokenizer absent")
    def test_short_replies_exact_tokenizer(self):
        metrics=m.token_metrics(m.DEFAULT_TOKENIZER)
        self.assertEqual(metrics["sample_count"],32)
        self.assertEqual(metrics["over_48_tokens"],[])

if __name__=="__main__":
    unittest.main()

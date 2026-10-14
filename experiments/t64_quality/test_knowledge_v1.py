"""knowledge_v1 corpus pipeline: fact rendering, hold-out split, contamination screen (CPU only, no network)."""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "knowledge_v1"))
import kv1_render as R  # noqa: E402
import kv1_screen as S  # noqa: E402

LABELS = {"Q5": "human", "Q6": "writer", "Q142": "France", "Q90": "Paris"}
ENT = {"qid": "Q142", "title": "France", "label": "France", "desc": "country in Western Europe",
       "claims": {"P36": [{"q": "Q90"}], "P31": [{"q": "Q5"}], "P571": [{"time": "+0843-08-00T00:00:00Z", "prec": 10}],
                  "P17": [{"q": "Q142"}], "P1082": [{"amount": "+67000000", "unit": None, "pt": "+2023-01-01T00:00:00Z"}]}}


class Render(unittest.TestCase):
    def test_each_fact_has_at_least_four_paraphrases_and_qa(self):
        facts = R.entity_facts(ENT, LABELS, random.Random(1))
        pids = {f["pid"] for f in facts}
        self.assertIn("P36", pids)
        self.assertNotIn("P17", pids)  # self-referential value dropped
        for f in facts:
            self.assertGreaterEqual(len(set(f["stmts"])), 4, f["pid"])
            self.assertGreaterEqual(len(f["qas"]), 2, f["pid"])

    def test_doc_contains_four_statements_two_qa_and_is_shuffled_differently(self):
        facts = R.entity_facts(ENT, LABELS, random.Random(1))
        d1 = R.render_doc(ENT, facts, random.Random(10))
        d2 = R.render_doc(ENT, facts, random.Random(11))
        self.assertNotEqual(d1, d2)
        self.assertGreaterEqual(d1.count("Paris"), 5)  # >=4 paraphrases + >=2 QA answers mention the capital
        self.assertIn("Q:", d1 + d2)
        self.assertEqual(R.render_doc(ENT, facts, random.Random(10)), d1)  # seeded determinism

    def test_date_prepositions(self):
        rng = random.Random(0)
        self.assertEqual(R.fmt_time({"time": "+1901-00-00T00:00:00Z", "prec": 9}, rng), "1901")
        self.assertIsNone(R.fmt_time({"time": "+1901-00-00T00:00:00Z", "prec": 7}, rng))
        self.assertEqual(R.fmt_time({"time": "-0044-03-15T00:00:00Z", "prec": 10}, rng), "March 44 BC")

    def test_heldout_fraction_and_stability(self):
        n = sum(R.is_heldout(f"Q{i}", 64) for i in range(20000))
        self.assertAlmostEqual(n / 20000, 0.10, delta=0.01)
        self.assertEqual(R.is_heldout("Q42", 64), R.is_heldout("Q42", 64))


class Screen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.idx = S.build_index(S.load_eval())

    def test_drops_verbatim_eval_prompt_and_8gram(self):
        self.assertIsNotNone(S.check("Intro. Why do we have leap years? Because the orbit takes 365.25 days.", self.idx))
        self.assertIsNotNone(S.check("x y z why does an object float in water even when it is heavy", self.idx))

    def test_keeps_general_knowledge_on_same_topic(self):
        self.assertIsNone(S.check("Leap years add one day to February because Earth needs about 365.25 days to orbit the Sun.", self.idx))
        self.assertIsNone(S.check("Paris is the capital of France. The capital of France is Paris.", self.idx))


if __name__ == "__main__":
    unittest.main()

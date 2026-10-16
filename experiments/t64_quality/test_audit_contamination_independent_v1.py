import unittest
from experiments.t64_quality import audit_contamination_independent_v1 as A


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.idx = A.Index(A.load_eval())

    def methods(self, text, **kw):
        return {h[0].split("+")[0] for h in self.idx.check_text(A.words(text), "t", **kw)}

    def test_exact_and_near_duplicate_flagged(self):
        m = self.methods("What is the difference between weather and climate?")
        self.assertIn("M1_whole_unit", m); self.assertIn("M2_minhash_jaccard>=0.5", m)
        self.assertIn("M2_minhash_jaccard>=0.5", self.methods("Hey, what is the difference between weather and climate really?"))

    def test_unrelated_not_flagged(self):
        self.assertEqual(self.methods("Tell me a short story about a dog who learns to paint with his tail."), set())

    def test_pretrain_requires_answer(self):
        self.assertEqual(self.methods("Expansion Pak change memory Nintendo 64 how did", require_answer=True, use_minhash=False), set())

if __name__ == "__main__":
    unittest.main()

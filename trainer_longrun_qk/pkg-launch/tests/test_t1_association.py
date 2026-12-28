"""Separate raw favorites, crossed preferences and exact ties."""
import unittest
from types import SimpleNamespace
import torch
from experiments import t1_association as study
from experiments import haidass_association as original


def pair(i, x, y):
    return dict(ids=(i, i+1), logp=[[x, 0], [y, 0]], margin_nats=x-y)


class T1Test(unittest.TestCase):
    def test_prior_and_question_contrast(self):
        rows = [pair(0, 3, 1), pair(2, 1, -1), pair(4, -1, -3), pair(6, -1, 1)]
        counts = study.describe(rows)
        self.assertEqual(counts["same_favorite"], 2)
        self.assertEqual(counts["raw"]["own"], 1)
        self.assertEqual(counts["raw"]["swapped"], 1)
        self.assertEqual(counts["joint"]["positive"], 3)

    def test_flips_and_ties(self):
        left = [pair(0, 1, -2), pair(2, -1, 2), pair(4, 1, 1)]
        right = [pair(0, -1, 2), pair(2, 3, -1), pair(4, 0, 1)]
        self.assertEqual(study.describe(left)["joint"]["tie"], 1)
        self.assertEqual(study.describe(right)["raw"]["tie"], 1)
        ids = study.compare(left, right)["ids"]
        self.assertEqual(ids, dict(to_positive=[(2, 3)], to_negative=[(0, 1)], joint_tie=[(4, 5)],
                                   to_own=[2, 3], from_own=[0, 1], question_tie=[4]))

    def test_tail_score(self):
        class Fake:
            model = SimpleNamespace(embed_tokens=SimpleNamespace(weight=torch.zeros(1)))

            def __call__(self, ids, use_cache):
                assert not use_cache
                return SimpleNamespace(logits=torch.nn.functional.one_hot((ids+1) % 8, 8).float())
        adapter = original.Reader(study.T1(Fake()), None, False)
        scores = list(adapter._loglikelihood_tokens([(None, [1, 2], [3, 4]), (None, [1], [4])]))
        row = torch.tensor([1.] + [0.]*7).log_softmax(0)
        self.assertAlmostEqual(scores[0][0], 2*row[0].item(), places=5)
        self.assertAlmostEqual(scores[1][0], row[1].item(), places=5)

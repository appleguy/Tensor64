"""Check causal answer shifts, pairing and source attribution without model files."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from experiments import haidass_association as study


class Next:
    embed = SimpleNamespace(weight=torch.zeros(1))

    def __call__(self, x, *, pkm):
        return (torch.nn.functional.one_hot((x + int(pkm)) % 8, 8).float(),)


class AssignmentTest(unittest.TestCase):
    def test_tail_likelihood(self):
        reader = study.Reader(Next(), None, True)
        requests = [(None, [1, 2], [3, 4, 6]), (None, [3], [4])]
        got = [lp for lp, _ in reader._loglikelihood_tokens(requests)]
        row = torch.tensor([1.] + [0.]*7).log_softmax(0)
        self.assertAlmostEqual(got[0], float(2*row[0] + row[1]), places=5)
        self.assertAlmostEqual(got[1], float(row[0]), places=5)
        with self.assertRaises(ValueError):
            list(reader._loglikelihood_tokens([(None, [1]*128, [2])]))

    def test_sign_and_preference_differ(self):
        def row(margin, prefer):
            return dict(ids=(1, 2), margin_nats=margin, both_prefer_own=prefer)
        a = study.summarize(dict(primary=[row(3, True)], held=[row(-1, False)]))
        b = study.summarize(dict(primary=[row(3, True)], held=[row(1, False)]))
        self.assertFalse(a["both_forms"]["positive"])
        self.assertTrue(b["both_forms"]["positive"])
        self.assertFalse(b["both_forms"]["both_prefer_own"])
        self.assertEqual(study.flips(a, b)["both_forms"]["positive"]["gained"], [(1, 2)])

    def test_inverse_source_shuffle(self):
        for step in (1, 32):
            data = torch.arange(128).view(1, 128, 1).expand(3, -1, -1)
            shuffled = data[:, np.random.default_rng(20261227+step).permutation(128)]
            self.assertTrue(torch.equal(data, study.original_order(shuffled, step)))

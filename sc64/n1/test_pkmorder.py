"""Tiny fixed-history tests for the two P1c lookup sites. No checkpoint or GPU."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from sc64.n1.pkmorder import decode_picks


class Site:
    def __init__(self, offset):
        self.offset = offset

    def pick(self, q, k):
        # Distinguish padding, head, rank (descending) and depth in the row ID.
        ids = (q[:, None, None] * 128 + torch.arange(4)[:, None] * k
               + torch.arange(k - 1, -1, -1) + self.offset)
        return ids, None


class Panel:
    def __init__(self):
        self.m = SimpleNamespace(pkm=Site(0))
        self.m.pkm.deep = Site(131072)
        self.calls = 0

    def step(self, histories):
        self.calls += 1
        width = max(map(len, histories))
        q = torch.arange(len(histories) * width)
        for site in (self.m.pkm, self.m.pkm.deep):
            rows, _ = site.pick(q, 32)
            assert rows.shape == (len(q), 4, 32)
        logits = np.zeros((len(histories), 10))
        logits[:, (self.calls + 1) % 9] = 1
        return logits


class TestDecode(unittest.TestCase):
    def setUp(self):
        self.model = Panel()
        self.prompts = [[10] * (i % 3 + 1) for i in range(317)]
        self.saved = dict(tokens=[list(range(1, 9)) for _ in range(317)], stop=[0] * 317, length=[9] * 317)

    def test_two_sites_and_true_decode_only(self):
        self.saved["stop"][192] = 199
        result = decode_picks(self.model, self.prompts, self.saved)
        self.assertEqual(self.model.calls, 8)
        self.assertEqual(result["ids"].shape, (32, 8, 2, 4, 32))
        self.assertEqual(result["ids"].dtype, np.uint32)
        self.assertEqual(result["next_match"].sum(), 255)
        self.assertFalse(result["next_match"][0, 7])
        for b, i in enumerate(range(192, 224)):
            for t in range(1, 9):
                last = b * (3 + t) + i % 3 + t
                for s in range(2):
                    expected = 131072 * s + last * 128 + np.arange(128).reshape(4, 32)[:, ::-1]
                    np.testing.assert_array_equal(result["ids"][b, t - 1, s], expected)
        self.assertNotIn("pick", vars(self.model.m.pkm))
        self.assertNotIn("pick", vars(self.model.m.pkm.deep))

    def test_no_padding_after_an_early_stop(self):
        self.saved["length"][212] = 8
        with self.assertRaisesRegex(ValueError, "incomplete"):
            decode_picks(self.model, self.prompts, self.saved)
        self.assertEqual(self.model.calls, 0)

    def test_missing_lookup_stops_capture(self):
        self.model.step = lambda hist: np.zeros((len(hist), 10))
        with self.assertRaisesRegex(ValueError, "missing"):
            decode_picks(self.model, self.prompts, self.saved)
        self.assertNotIn("pick", vars(self.model.m.pkm))

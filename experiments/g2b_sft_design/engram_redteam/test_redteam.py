"""Focused CPU tests for Engram red-team measurement semantics."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from experiments.g2b_sft_design.engram_redteam.contribution_probe import EngramAblator
from experiments.g2b_sft_design.engram_redteam.row_probe import (
    context, gini_counts, hash_numpy, histogram, pack_documents,
)
from experiments.t64_quality.engram_v2 import EngramV2, engram_v2_indices


class RedteamTests(unittest.TestCase):
    def test_hash_8_heads_exactly_matches_production(self):
        docs = [np.asarray([9, 14, 9, 4, 9, 2, 1, 22], dtype=np.uint32)]
        packed, positions = pack_documents(docs)
        expected = engram_v2_indices(
            torch.tensor(docs[0][None, :].astype(np.int64), dtype=torch.long),
            (2, 3), 4, (17, 19), sentinel=512,
            left_ctx=torch.full((1, 2), 3, dtype=torch.long), seed=123,
        )
        for oi, n in enumerate((2, 3)):
            for h in range(4):
                result = hash_numpy(context(packed, positions, n),
                                    n, h, 123, (17, 19)[oi])
                np.testing.assert_array_equal(result, expected[oi][h].numpy()[0])

    def test_document_boundaries_never_mix_ngrams(self):
        docs = [np.array([11, 22, 33], dtype=np.uint32),
                np.array([44, 55], dtype=np.uint32)]
        seq, pos = pack_documents(docs)
        triplets = context(seq, pos, 3)
        self.assertEqual([int(a[3]) for a in triplets], [3, 3, 44])
        self.assertEqual([int(a[4]) for a in triplets], [3, 44, 55])

    def test_hit_gini_and_bins(self):
        x = np.array([0, 1, 1, 2], dtype=np.int64)
        self.assertAlmostEqual(gini_counts(x), 0.375)
        self.assertEqual(histogram(x)["0"], 1)
        self.assertEqual(histogram(x)["2-3"], 1)

    def test_full_probe_exactness_and_order_zeroing(self):
        torch.manual_seed(1996)
        eng = EngramV2(16, 512, dict(orders=[2, 3], heads=4, d_head=4,
                                     rows=[17, 19], seed=7, table_bits=4))
        with torch.no_grad():
            eng.v_proj.weight.normal_(0, 0.1)  # otherwise zero-init is exact identity
        eng.eval()
        ids = torch.tensor([[9, 8, 1, 17]], dtype=torch.long)
        x = torch.randn(1, 4, 16)
        left = torch.full((1, 2), 3, dtype=torch.long)
        with torch.no_grad():
            want, _ = eng(x, ids, left_ctx=left, qat=False)
            probe = EngramAblator(eng, qat=False)
            probe.install()
            got, _ = eng(x, ids, left_ctx=left, qat=False)
            torch.testing.assert_close(got, want, atol=0, rtol=0)
            probe.mode = "without_order2"
            w2, _ = eng(x, ids, left_ctx=left, qat=False)
            probe.mode = "without_order3"
            w3, _ = eng(x, ids, left_ctx=left, qat=False)
            probe.restore()
        self.assertGreater(float((want-w2).abs().max()), 0)
        self.assertGreater(float((want-w3).abs().max()), 0)
        self.assertGreater(float((w2-w3).abs().max()), 0)


if __name__ == "__main__":
    unittest.main()

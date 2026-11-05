"""Numerical checks that prevent invalid head-rank and BPB comparisons."""
import unittest
import numpy as np
import torch

from cost import packed
from run import bootstrap, truncate, windows


class NumericalChecks(unittest.TestCase):
    def test_windows_cover_every_target_and_reset(self):
        ids = list(range(2, 602))
        chunks = list(windows(ids))
        self.assertEqual([y for _, ys in chunks for y in ys], ids)
        self.assertTrue(all(x == [0] + y[:-1] for x, y in chunks))

    def test_full_svd_reconstructs_and_truncation_is_optimal(self):
        torch.manual_seed(41)
        w = torch.randn(16, 8)
        a, b = truncate(w, 8)
        torch.testing.assert_close(a @ b, w, rtol=1e-5, atol=1e-6)
        a, b = truncate(w, 3)
        s = torch.linalg.svdvals(w.double())
        self.assertAlmostEqual(float((w-a@b).double().square().sum()), float(s[3:].square().sum()), places=4)

    def test_byte_weighted_and_paired_intervals(self):
        # Unequal-length documents: byte-weighting must differ from a mean of BPBs.
        counts = np.array([1, 99])
        nll = np.array([[1, 198], [2, 199], [3, 200]], dtype=float) * np.log(2)
        result = bootstrap(nll, counts)
        self.assertAlmostEqual(result['bpb'][0], 1.99)
        self.assertEqual(result['delta_vs_r128_95'][2], [0., 0.])
        self.assertEqual(result, bootstrap(nll, counts))

    def test_real_tiled_payloads(self):
        self.assertEqual(packed(128, 512) + packed(16384, 128), 1089792)
        self.assertEqual(packed(192, 512) + packed(16384, 192), 1634688)
        self.assertEqual(packed(256, 512) + packed(16384, 256), 2179584)
        with self.assertRaises(ValueError):
            packed(16384, 96)


if __name__ == '__main__':
    unittest.main()

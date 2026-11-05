import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""Synthetic host cache checks, not target validation."""
import copy
import unittest
import torch
from benchmarks.n64.kernels.abi_v2.attention_cache_v2 import AttentionCache
from benchmarks.n64.kernels.abi_v2.attention_scalar_v2 import attention


class CacheTest(unittest.TestCase):
    def test_chunking_and_ownership(self):
        gen = torch.Generator().manual_seed(340)
        q = torch.randn(4, 7, 8, generator=gen).tolist()
        k = torch.randn(2, 7, 8, generator=gen).tolist()
        v = torch.randn(2, 7, 8, generator=gen).tolist()
        positions = [0, 2, 4, 7, 8, 12, 15]
        full = attention(q, k, v, positions, positions)
        for sizes in ((1,)*7, (2, 3, 2), (7,)):
            cache = AttentionCache()
            start = 0
            for size in sizes:
                end = start + size
                kc = copy.deepcopy([head[start:end] for head in k])
                vc = copy.deepcopy([head[start:end] for head in v])
                result = cache.append_and_attend([head[start:end] for head in q], kc, vc, positions[start:end])
                self.assertEqual(result, [head[start:end] for head in full])
                kc[0][0][0] = 99999
                self.assertNotEqual(cache.keys[0][start][0], 99999)
                start = end

    def test_failure_does_not_publish(self):
        cache = AttentionCache()
        cache.append_and_attend([[[1.0]]], [[[1.0]]], [[[2.0]]], [3])
        snapshot = copy.deepcopy((cache.positions, cache.keys, cache.values))
        for q, k, v, pos in (([[[1.0]]], [[[1.0]]], [[[2.0]]], [3]),
                             ([[[1.0]]], [[[float('nan')]]], [[[2.0]]], [4]),
                             ([[[1.0]]], [[[1.0]]], [[[2.0]]], [True]),
                             ([[[1e308]]], [[[1e308]]], [[[2.0]]], [4]),
                             ([[[0.0], [0.0]]], [[[0.0], [0.0]]], [[[1e308], [1e308]]], [4, 5]),
                             ([[[1.0]]], [[[1.0], [2.0]]], [[[2.0]]], [4])):
            with self.assertRaises(ValueError):
                cache.append_and_attend(q, k, v, pos)
            self.assertEqual((cache.positions, cache.keys, cache.values), snapshot)

    def test_finite_overflow_does_not_publish(self):
        for q, k, v, pos, message in (
            ([[[1e308]]], [[[1e308]]], [[[2.0]]], [4], 'nonfinite attention score'),
            ([[[0.0], [0.0]]], [[[0.0], [0.0]]], [[[1e308], [1e308]]], [4, 5], 'nonfinite attention output'),
        ):
            cache = AttentionCache()
            cache.append_and_attend([[[1.0]]], [[[1.0]]], [[[2.0]]], [3])
            snapshot = copy.deepcopy((cache.positions, cache.keys, cache.values))
            with self.assertRaisesRegex(ValueError, message):
                cache.append_and_attend(q, k, v, pos)
            self.assertEqual((cache.positions, cache.keys, cache.values), snapshot)

if __name__ == '__main__':
    unittest.main()

"""Host-only, deterministic numerical regression for external-memory attention."""
import unittest

import numpy as np

from experiments.t64_quality.tiered_attention_reference import (
    IOStats, KVSegment, full_causal_attention, split_tiers, tiled_causal_attention,
)


class TestTieredAttentionReference(unittest.TestCase):
    def test_causal_full_vs_tiled_256_through_4096(self):
        # Both GQA and MQA; loop count tests independent and loop-shared KV.
        for length in (256, 512, 1024, 2048, 4096):
            for kv_heads in (1, 2):
                rng = np.random.default_rng(8100 + length + kv_heads)
                k0 = rng.normal(size=(length, kv_heads, 16)).astype(np.float32)
                v0 = rng.normal(size=k0.shape).astype(np.float32)
                positions = [length - 3, length - 2, length - 1]
                for loops, shared in ((1, False), (3, False), (3, True)):
                    for loop in range(loops):
                        # Unshared loops receive distinct per-loop K/V; shared
                        # loops reuse loop-zero K/V with different Q vectors.
                        if shared or loop == 0:
                            k, v = k0, v0
                        else:
                            k = (k0 + loop * 0.025).astype(np.float32)
                            v = (v0 - loop * 0.05).astype(np.float32)
                        q = rng.normal(size=(len(positions), 8, 16)).astype(np.float32)
                        with self.subTest(length=length, kv_heads=kv_heads,
                                          loops=loops, shared=shared, loop=loop):
                            oracle = full_causal_attention(q, k, v, positions)
                            stats = IOStats()
                            got = tiled_causal_attention(
                                q, split_tiers(k, v), positions,
                                tile_tokens=37, stats=stats,
                            )
                            np.testing.assert_allclose(got, oracle, rtol=1e-11, atol=1e-11)
                            self.assertGreater(stats.tile_reads["hot"], 0)
                            if length > 768:
                                self.assertGreater(stats.kv_bytes_read["cold"], 0)

    def test_hot_fast_path_has_no_external_reads(self):
        rng = np.random.default_rng(7201)
        k = rng.normal(size=(4096, 2, 16)).astype(np.float32)
        v = rng.normal(size=k.shape).astype(np.float32)
        q = rng.normal(size=(1, 8, 16)).astype(np.float32)
        hot_start = 4096 - 256
        hot = KVSegment("hot", hot_start, k[hot_start:], v[hot_start:])
        stats = IOStats()
        actual = tiled_causal_attention(q, [hot], [4095], tile_tokens=64, stats=stats)
        expected = full_causal_attention(
            q, k[hot_start:], v[hot_start:], [4095], key_start=hot_start,
        )
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-11)
        self.assertEqual(stats.kv_bytes_read["cold"], 0)
        self.assertEqual(stats.kv_bytes_read["warm"], 0)
        # One physical tile fetch per KV head, shared by all four query heads.
        self.assertEqual(stats.kv_bytes_read["hot"], 256 * 2 * 2 * 16 * 4)
        self.assertEqual(stats.tile_reads["hot"], 4 * 2)
        self.assertEqual(stats.peak_tile_kv_bytes, 64 * 2 * 16 * 4)

    def test_large_logits_stability_and_causal_mask(self):
        k = np.zeros((20, 2, 4), dtype=np.float64)
        v = np.arange(20 * 2 * 4, dtype=np.float64).reshape(20, 2, 4)
        k[:, :, 0] = np.linspace(-100, 100, 20)[:, None]
        q = np.zeros((3, 8, 4), dtype=np.float64)
        q[:, :, 0] = np.array([1e3, -1e3, 1e3])[:, None]
        positions = [0, 10, 19]
        oracle = full_causal_attention(q, k, v, positions)
        actual = tiled_causal_attention(q, split_tiers(k, v, hot_tokens=3, warm_tokens=4),
                                        positions, tile_tokens=5)
        np.testing.assert_allclose(actual, oracle, atol=1e-11, rtol=1e-11)
        self.assertTrue(np.all(np.isfinite(actual)))
        np.testing.assert_allclose(actual[0, 0], v[0, 0])

    def test_invalid_coverage_and_bad_gqa(self):
        q = np.zeros((1, 6, 4), np.float32)
        k = np.zeros((2, 4, 4), np.float32)
        v = np.zeros_like(k)
        with self.assertRaisesRegex(ValueError, "multiple"):
            tiled_causal_attention(q, [KVSegment("hot", 0, k, v)], [1])
        q = np.zeros((1, 8, 4), np.float32)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            tiled_causal_attention(
                q, [KVSegment("cold", 0, k, v), KVSegment("hot", 3, k, v)], [1],
            )
        with self.assertRaisesRegex(ValueError, "positions"):
            tiled_causal_attention(q, [KVSegment("hot", 0, k, v)], [3])
        with self.assertRaisesRegex(ValueError, "positive"):
            tiled_causal_attention(q, [KVSegment("hot", 0, k, v)], [1], tile_tokens=0)


if __name__ == "__main__":
    unittest.main()

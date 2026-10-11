"""Separate 256-token resident KV from logical external history."""
import unittest
from dataclasses import replace

from experiments.t64_quality.tiered_memory_policy import (
    EFFECTIVE_HISTORY_CANDIDATES, HOT_CONTEXT_TOKENS,
    KVGeometry, PROVISIONAL_SAFETY_BYTES, kv_tiers,
)


class TestTieredMemoryPolicy(unittest.TestCase):
    def test_owner_constants(self):
        self.assertEqual(HOT_CONTEXT_TOKENS, 256)
        self.assertEqual(PROVISIONAL_SAFETY_BYTES, 512 * 1024)
        self.assertEqual(EFFECTIVE_HISTORY_CANDIDATES, (512, 1024, 2048, 4096))

    def test_unshared_shared_and_mqa_sizes(self):
        base = KVGeometry()
        self.assertEqual(base.bytes_per_token, 3072)
        self.assertEqual(replace(base, share_across_loops=True).bytes_per_token, 1024)
        self.assertEqual(replace(base, share_across_loops=True, kv_heads=1).bytes_per_token, 512)
        for plan in (
            base, replace(base, share_across_loops=True),
            replace(base, share_across_loops=True, kv_heads=1),
        ):
            sizes = [kv_tiers(plan, ctx) for ctx in EFFECTIVE_HISTORY_CANDIDATES]
            self.assertEqual(len(set(x["rdram_hot_kv_bytes"] for x in sizes)), 1)
            self.assertEqual(sizes[-1]["total_logical_kv_bytes"],
                             4096 * plan.bytes_per_token)
            for x in sizes:
                self.assertEqual(
                    x["rdram_hot_kv_bytes"] + x["external_warm_kv_bytes"]
                    + x["external_cold_kv_bytes"],
                    x["total_logical_kv_bytes"],
                )
                self.assertEqual(x["resident_hot_tokens"], 256)

    def test_validation(self):
        with self.assertRaises(ValueError):
            KVGeometry(kv_heads=0)
        with self.assertRaises(ValueError):
            kv_tiers(KVGeometry(), 0)
        self.assertEqual(kv_tiers(KVGeometry(), 1)["rdram_hot_kv_bytes"], 3072)


if __name__ == "__main__":
    unittest.main()

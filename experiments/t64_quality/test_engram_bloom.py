"""Fail-closed Bloom membership and full held-out replay regression."""
import unittest

from experiments.t64_quality.engram_bloom import GramBloom, build_bloom
from experiments.t64_quality.engram_replay import (
    build_table, replay, replay_one_read_policy,
)


class GramBloomTests(unittest.TestCase):
    def test_roundtrip_no_false_negatives(self):
        train = {"sample": [(i, i + 1, i + 2, i + 3)
                            for i in range(300)]}
        table = build_table(train, 4093)
        b = build_bloom(table, 32 * 1024, hashes=5)
        restored = GramBloom.from_bytes(b.to_bytes())
        for _, gram in table.exact_keys:
            self.assertTrue(restored.might_contain(gram))
        self.assertEqual(restored.stats.rejects, 0)
        self.assertEqual(restored.nbytes, 32768)
        self.assertEqual(restored.hashes, 5)

    def test_corrupt_filter_fails(self):
        b = GramBloom(32, hashes=2)
        encoded = bytearray(b.to_bytes())
        encoded[-1] ^= 7
        with self.assertRaisesRegex(ValueError, "corrupt"):
            GramBloom.from_bytes(bytes(encoded))
        with self.assertRaises(ValueError):
            GramBloom.from_bytes(b"bad")
        with self.assertRaises(ValueError):
            GramBloom(0)
        with self.assertRaises(ValueError):
            GramBloom(64, hashes=13)

    def test_filter_avoids_unknown_reads_without_changing_answers(self):
        train = {"doc": [(1, 2, 3, 4, 5, 6)]}
        table = build_table(train, 127)
        # Long unrelated span and one record known to training.
        heldout = [(1, 2, 3, 6, 111, 222, 333, 444, 555, 666),
                   (1, 2, 3, 4, 5, 6)]
        no_filter = replay(table, heldout, cache_sectors=0)
        bloom = build_bloom(table, 2048)
        filtered = replay(table, heldout, cache_sectors=0, presence=bloom)
        self.assertEqual(filtered["engram_matches"], no_filter["engram_matches"])
        self.assertEqual(filtered["lookup_requests"], no_filter["lookup_requests"])
        self.assertLess(filtered["sd_sector_reads_proxy"],
                        no_filter["sd_sector_reads_proxy"])
        self.assertGreater(filtered["prefilter_skipped_sd_requests"], 0)
        self.assertEqual(filtered["hidden_or_corrupt_known_matches"], 0)
        self.assertEqual(filtered["false_matches"], 0)

    def test_one_read_policy_bounds_tail_and_counts_dropped_matches(self):
        table = build_table({"tr": [(1, 2, 3, 4, 5, 6, 7)]}, 4093)
        blooms = build_bloom(table, 8192)
        for prefer_trigram in (False, True):
            bounded = replay_one_read_policy(
                table, [(1, 2, 3, 4, 5, 6, 7)], presence=blooms,
                cache_sectors=0, prefer_trigram=prefer_trigram,
            )
            self.assertEqual(bounded["p99_reads_per_token"], 1)
            self.assertEqual(bounded["mean_reads_per_token"], 1)
            self.assertEqual(bounded["possible_matched_records"], 10)
            self.assertEqual(bounded["served_matched_records"], 5)
            self.assertEqual(bounded["known_matches_deferred_by_budget"], 5)

    def test_prevent_corrupted_membership_index(self):
        # A deliberately all-zero index must fail loudly rather than silently
        # discarding a known Engram. This is the right safety property.
        table = build_table({"doc": [(9, 8, 7, 6)]}, 101)
        broken = GramBloom(256)
        with self.assertRaisesRegex(AssertionError, "false negative"):
            replay(table, [(9, 8, 7, 6)], cache_sectors=4,
                   presence=broken)


if __name__ == "__main__":
    unittest.main()

"""Deterministic host regressions for bounded Engram sector replay."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.t64_quality.engram_store import (
    EMPTY_SECTOR, RECORD_HEADER, SECTOR_BYTES, SectorFile, SectorTable,
    key_fingerprint, make_payload, ngram_slot, pack_record, unpack_record,
)
from experiments.t64_quality.engram_replay import (
    SectorLRU, build_table, evaluate, iter_grams, replay,
    sample_token_windows, percentile,
)


class EngramStoreTests(unittest.TestCase):
    def test_stable_slot_and_record(self):
        # Compute expected independent of the implementation's zip loop.
        a, b, c = 17, 655, 8191
        expected2 = (((a * 0x9E3779B1) & 0xFFFFFFFF)
                     ^ ((b * 0x85EBCA77) & 0xFFFFFFFF)) % 4093
        expected3 = (((a * 0xC2B2AE3D) & 0xFFFFFFFF)
                     ^ ((b * 0x27D4EB2F) & 0xFFFFFFFF)
                     ^ ((c * 0x165667B1) & 0xFFFFFFFF)) % 4093
        self.assertEqual(ngram_slot((a, b), 4093), expected2)
        self.assertEqual(ngram_slot((a, b, c), 4093), expected3)
        payload = make_payload((a, b, c))
        self.assertEqual(len(payload), 256)  # INT8 placeholder, not FP16
        raw = pack_record(3, (a, b, c), payload)
        self.assertEqual(len(raw), 512)
        self.assertEqual(unpack_record(raw, 3, (a, b, c)), (True, payload))
        self.assertEqual(unpack_record(raw, 3, (a, b, c - 1)), (False, b""))
        self.assertEqual(unpack_record(EMPTY_SECTOR, 3, (a, b, c)), (False, b""))
        damaged = bytearray(raw)
        damaged[RECORD_HEADER.size] ^= 0x3F
        with self.assertRaisesRegex(ValueError, "CRC mismatch"):
            unpack_record(bytes(damaged), 3, (a, b, c))

    def test_collision_first_wins_and_no_false_positive(self):
        t = SectorTable(1)
        self.assertTrue(t.insert((1, 2)))
        self.assertTrue(t.insert((1, 2)))  # dedup
        self.assertFalse(t.insert((2, 3)))  # guaranteed same physical slot
        self.assertEqual(t.stats.inserted, 1)
        self.assertEqual(t.stats.duplicates, 1)
        self.assertEqual(t.stats.collisions, 1)
        raw = t.read_sector(2, 0)
        self.assertTrue(unpack_record(raw, 2, (1, 2))[0])
        self.assertFalse(unpack_record(raw, 2, (2, 3))[0])

    def test_export_and_reopen_round_trip(self):
        table = SectorTable(127)
        table.insert((7, 8), bytes(range(64)))
        table.insert((6, 7, 8), bytes(range(40)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.eng"
            table.export(path)
            self.assertEqual(path.stat().st_size, (1 + 2 * 127) * 512)
            with self.assertRaises(FileExistsError):
                table.export(path)
            with SectorFile(path) as store:
                self.assertEqual(store.count, len(table.rows))
                for gram in ((7, 8), (6, 7, 8), (66, 77, 88)):
                    head = len(gram)
                    slot = ngram_slot(gram, 127)
                    self.assertEqual(store.read_sector(head, slot), table.read_sector(head, slot))
                    valid, _ = unpack_record(store.read_sector(head, slot), head, gram)
                    self.assertEqual(valid, (head, tuple(gram)) in table.exact_keys)
                with self.assertRaises(ValueError):
                    store.read_sector(2, 127)
            # Invalid header and truncated file must fail closed.
            with path.open("r+b") as f:
                f.truncate(40)
            with self.assertRaises(ValueError):
                SectorFile(path)

    def test_cache_includes_negative_sectors(self):
        t = SectorTable(17)
        c = SectorLRU(2, t.read_sector)
        target = ngram_slot((9, 10), 17)
        self.assertEqual(c.fetch(2, target), (EMPTY_SECTOR, False))
        self.assertEqual(c.fetch(2, target), (EMPTY_SECTOR, True))
        self.assertEqual(len(c.entries), 1)
        self.assertEqual(SectorLRU(0, t.read_sector).fetch(2, target)[1], False)
        with self.assertRaises(ValueError):
            SectorLRU(-1, t.read_sector)

    def test_replay_distinguishes_coverage_from_cache_hit(self):
        train = {"toy": [(1, 2, 3, 4, 1, 2, 3, 4)]}
        tab = build_table(train, 97)
        val = [(1, 2, 3, 4, 1, 2, 3, 4)]
        cold = replay(tab, val, cache_sectors=0)
        warm = replay(tab, val, cache_sectors=64, second_pass=True)
        self.assertEqual(cold["lookup_requests"], 12)
        self.assertEqual(cold["cache_hits"], 0)
        self.assertEqual(cold["engram_matches"], 12)
        self.assertEqual(cold["sd_sector_reads_proxy"], 12)
        self.assertEqual(warm["engram_matches"], 24)
        self.assertGreater(warm["cache_hit_fraction"], cold["cache_hit_fraction"])
        self.assertLess(warm["mean_reads_per_token"], cold["mean_reads_per_token"])
        self.assertEqual(warm["false_matches"], 0)
        self.assertEqual(warm["hidden_or_corrupt_known_matches"], 0)
        self.assertEqual(cold["p99_reads_per_token"], 2)

    def test_realistic_sampling_nonoverlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "val.bin"
            np.arange(2048, dtype="<u2").tofile(p)
            samples, summary = sample_token_windows(p, windows=4, tokens_per_window=128)
            self.assertEqual(len(samples), 4)
            self.assertEqual(summary["sample_tokens"], 512)
            self.assertNotEqual(samples[0], samples[-1])
            self.assertEqual(len(list(iter_grams(samples))), 4 * 126)
            with self.assertRaises(ValueError):
                sample_token_windows(p, windows=20, tokens_per_window=128)

    def test_evaluation_is_deterministic(self):
        train = {"fw": [(1, 2, 3, 4), (1, 2, 3, 5)]}
        val = {"heldout": [(1, 2, 3, 6), (1, 2, 3, 4)]}
        a = evaluate(train, val, slots_per_head=37, cache_sizes=(0, 2))
        b = evaluate(train, val, slots_per_head=37, cache_sizes=(0, 2))
        self.assertEqual(a, b)
        self.assertLess(a["results"]["heldout"]["0"]["engram_match_fraction"], 1.0)
        self.assertEqual(a["results"]["heldout"]["0"]["cache_hit_fraction"], 0.0)
        self.assertIn("1.5", a["per_token_slack_after_pi_only_ms"])

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            ngram_slot((1,), 100)
        with self.assertRaises(ValueError):
            ngram_slot((1, -1), 100)
        with self.assertRaises(ValueError):
            SectorTable(0)
        with self.assertRaises(ValueError):
            percentile([], 95)


if __name__ == "__main__":
    unittest.main()

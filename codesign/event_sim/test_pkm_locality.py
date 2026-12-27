"""Tests for ranked P1c layout and prompt-local reuse.

Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-half-086.312
"""
import io
import unittest

import numpy as np

from codesign.event_sim import pkm_locality as p
from codesign.event_sim import pkm_cache


class LocalityTest(unittest.TestCase):
    def test_cached_middle_can_still_be_transferred(self):
        order = list(range(12))
        self.assertEqual(pkm_cache.cost(set(), {4}, order), (0, 0, 0, 0.0))
        self.assertEqual(pkm_cache.cost({1, 9}, {3, 5, 11}, order)[:3], (1, 9, 2))
        self.assertEqual(pkm_cache.cost({0, 9}, {1, 5}, order)[:3], (2, 2, 0))

    def test_unique_demand_count_and_static_fill(self):
        # Duplicate row 4 occurs more times, but in fewer site lookups than 1.
        ids = np.array([[[[[4, 4, 4, 1]], [[2, 1, 2, 2]]]]])
        ranked = pkm_cache.frequent_rows(ids)
        self.assertEqual(ranked, [1, 2, 4])
        summary, _ = pkm_cache.evaluate(ids, list(range(9)), 2, "static", ranked)
        self.assertEqual(summary["fill"]["sectors"], 2)
        self.assertEqual(summary["hits"], 3)
        self.assertEqual(summary["misses"], 1)
        self.assertEqual(summary["commands"], 1)
        self.assertEqual(summary["sites"]["7"]["sectors"], 0)

    def test_fully_cold_equivalence_and_placement_invariant_hits(self):
        rng = np.random.default_rng(18)
        ids = rng.integers(0, 64, (4, 8, 2, 2, 6))
        prompts = np.arange(4)
        rows = pkm_cache.analyze(ids, prompts, n=8, capacities=(8, 16))
        original = p.analyze(ids, prompts, 8)
        self.assertEqual(rows["selected"], original["chosen"])
        for name, layout in rows["placements"].items():
            for field in ("commands", "sectors", "proxy_ms"):
                self.assertAlmostEqual(layout["uncached"][field], original["holdout"][name]["legacy"]["token"][field])
            for policy in ("shared", "split", "static"):
                for capacity in ("8", "16"):
                    self.assertEqual(layout[policy][capacity]["hits"],
                                     rows["placements"]["identity"][policy][capacity]["hits"])

    def test_boundaries_and_multiplicity(self):
        # Distances 0, 1, 8, 9. Each lookup stands alone.
        rows = [0, 0, 1, 9, 18]
        ids = np.array([[rows, rows]])[None, ..., None, :]
        for distance, commands, sectors in [(0, 4, 4), (1, 3, 4), (8, 2, 11)]:
            d = p.demand(ids, distance)
            self.assertEqual(d["commands"].shape, (1, 1, 2))
            self.assertTrue(np.all(d["commands"] == commands))
            self.assertTrue(np.all(d["sectors"] == sectors))
        placed = p.addresses(ids, np.array([2, 1, 4, 3, 0]))
        self.assertEqual(placed[0, 0, 0, 0].tolist(), [2, 2, 1, 5, 18])
        with self.assertRaises(ValueError):
            p.addresses(ids, np.array([2, 1, 1, 3, 0]))

    def test_cross_site_snapshot_and_reset(self):
        seq = np.array([[[1, 2, 2], [3, 1, 3]], [[1, 3, 4], [4, 3, 1]]])
        # Row 1 hits even when the first touch (3) would evict it.
        hits = p.reuse(seq, 2)
        self.assertEqual(hits.tolist(), [[[2, 0, 0], [2, 0, 1]], [[3, 2, 0], [3, 0, 2]]])
        self.assertEqual(p.reuse(seq, 2, split=True)[:, :, 2].sum(), 0)
        self.assertTrue(np.array_equal(p.reuse(seq, 2), hits))
        twice = p.cache_sweep(np.stack([seq, seq]))
        self.assertEqual(twice["shared"]["unlimited"]["mean_hits_by_step"], [1, 5])
        self.assertEqual(twice["split"]["unlimited"]["mean_hits_by_step"], [0, 3])

    def test_published_order_and_fit_isolation(self):
        rng = np.random.default_rng(111)
        ids = rng.integers(0, 64, (4, 3, 2, 2, 4))
        prompts = np.array([192, 193, 194, 195])
        a = p.analyze(ids, prompts, 8)
        perms, scores, _ = p.fit(ids[::2], 8)
        for name, perm in perms.items():
            for site in (0, 1):
                reference = p.pkmorder.measure(ids[::2, :, site].reshape(6, -1),
                                               np.repeat(prompts[::2], 3), 8, perm, "C")
                got = scores[name][f"site{p.SITES[site]}"]
                for key, other in (("commands", "commands"), ("moved", "sectors"),
                                   ("sectors", "unique"), ("busy_ms", "proxy_ms")):
                    self.assertAlmostEqual(reference[key], got[other])
        ids[1::2] = 1
        b = p.analyze(ids, prompts, 8)
        self.assertEqual(a["fit"], b["fit"])
        self.assertEqual(a["chosen"], b["chosen"])
        self.assertNotEqual(a["holdout"], b["holdout"])

    def test_trace_metadata(self):
        def fixture(sites, match=True):
            f = io.BytesIO()
            np.savez(f, ids=np.zeros((32, 8, 2, 4, 32), np.uint32),
                     prompt_id=np.arange(192, 224), step=np.arange(1, 9), site=sites,
                     n=512, next_match=np.full((32, 8), match, bool))
            f.seek(0)
            return f
        self.assertEqual(p.read_trace(fixture([3, 7]))[0].shape, (32, 8, 2, 4, 32))
        for f in (fixture([7, 3]), fixture([3, 7], False)):
            with self.assertRaises(ValueError):
                p.read_trace(f)


if __name__ == "__main__":
    unittest.main()

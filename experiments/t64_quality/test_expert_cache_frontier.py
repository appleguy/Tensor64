"""Synthetic router and physically keyed cache invariants. No hardware I/O."""
import unittest

from experiments.t64_quality.expert_cache_frontier import (
    CACHE_SLOTS, SCENARIOS, ExpertLRU, compare_frontier,
    expert_route_events, picked_pair, quantile, replay_expert_cache,
    bandwidth_only_bounds,
)
from experiments.t64_quality.t64cs_hybrid import T64CSConfig


class TestExpertCacheFrontier(unittest.TestCase):
    def setUp(self):
        self.cfg = T64CSConfig(kv_share_loops=True)
        self.windows = [(i % 97 for i in range(12))]
        self.windows = [tuple(self.windows[0])]

    def test_deterministic_route_shapes_and_no_cross_layer_alias(self):
        for scenario in SCENARIOS:
            x = expert_route_events(self.windows, scenario=scenario, cfg=self.cfg)
            y = expert_route_events(self.windows, scenario=scenario, cfg=self.cfg)
            self.assertEqual(x, y)
            self.assertEqual(len(x), 12)
            self.assertEqual(len(x[0]), 24)
            for tok in x:
                for i in range(0, len(tok), 2):
                    self.assertEqual(tok[i][0], tok[i + 1][0])
                    self.assertNotEqual(tok[i][1], tok[i + 1][1])
                    self.assertGreaterEqual(tok[i][1], 0)
                    self.assertLess(tok[i][1], 32)

    def test_layer_locked_repeats_across_passes(self):
        events = expert_route_events(self.windows, scenario="per_layer_locked",
                                     cfg=self.cfg)
        for tok in events:
            self.assertEqual(tok[0:8], tok[8:16])
            self.assertEqual(tok[0:8], tok[16:24])

    def test_cache_capacity_and_key_identity(self):
        c = ExpertLRU(2)
        self.assertFalse(c.touch((0, 3)))
        self.assertTrue(c.touch((0, 3)))
        self.assertFalse(c.touch((1, 3)))  # same numeric ID, different physical weights
        self.assertFalse(c.touch((0, 4)))
        self.assertFalse(c.touch((0, 3)))  # older entry was evicted
        self.assertEqual(len(c.slots_lru), 2)
        c.reset()
        self.assertEqual(len(c.slots_lru), 0)

    def test_full_cartel_preload_requires_capacity(self):
        events = expert_route_events(self.windows, scenario="uniform", cfg=self.cfg)
        with self.assertRaises(ValueError):
            replay_expert_cache(
                events, experts_per_layer=32, physical_layers=4,
                rdram_slots=0, cart_slots=32, expert_bytes=297216,
                all_cart_preloaded=True)

    def test_full_cart_rom_zero_external_misses(self):
        events = expert_route_events(self.windows, scenario="uniform", cfg=self.cfg)
        cold = replay_expert_cache(
            events, experts_per_layer=32, physical_layers=4,
            rdram_slots=0, cart_slots=128, expert_bytes=297216,
            all_cart_preloaded=True)
        self.assertEqual(cold["sd_expert_misses"], 0)
        self.assertEqual(cold["pi_expert_fetches"], 12 * 24)
        self.assertEqual(cold["p99_pi_expert_fetches"], 24)
        self.assertEqual(cold["startup_cart_prefetch_bytes"], 128 * 297216)

    def test_warm_rdram_zero_miss_same_layer(self):
        events = [[(0, 2), (0, 3)]] * 10
        seen = replay_expert_cache(
            events, experts_per_layer=32, physical_layers=4,
            rdram_slots=2, cart_slots=128, expert_bytes=297216,
            all_cart_preloaded=True)
        self.assertEqual(seen["pi_expert_fetches"], 2)
        self.assertEqual(seen["rdram_expert_hits"], 18)
        self.assertEqual(seen["p95_pi_expert_fetches"], 2)  # 9/10 tokens hit
        self.assertEqual(seen["p99_pi_expert_fetches"], 2)
        self.assertEqual(seen["sd_expert_misses"], 0)

    def test_sd_small_cart_has_cold_misses(self):
        events = [[(0, n), (0, n+1)] for n in range(5)]
        result = replay_expert_cache(
            events, experts_per_layer=32, physical_layers=4,
            rdram_slots=0, cart_slots=2, expert_bytes=297216)
        self.assertGreater(result["sd_expert_misses"], 0)
        self.assertEqual(result["pi_expert_fetches"], 10)
        self.assertEqual(result["sd_paging_bytes_per_token"],
                         result["mean_sd_expert_fetches"] * 297216)

    def test_cache_bytes_budget_and_optimized_traffic(self):
        summary = compare_frontier({"toy": self.windows})
        cfg = summary["configuration"]
        self.assertEqual(cfg["per_expert_packed_bytes_estimated"], 297216)
        self.assertLess(5 * (297216 + 256),
                        cfg["analytical_rdram_bytes_after_engram_256KiB"])
        rows = summary["results"]["toy"]
        for scenario in SCENARIOS:
            a = rows[scenario]["global_lru"]["rom_fully_loaded"]["0"]
            b = rows[scenario]["global_lru"]["rom_fully_loaded"]["5"]
            pin = rows[scenario]["layer_pinned"]["rom_fully_loaded_pin5"]
            self.assertEqual(pin["rdram_pinned_experts"], 4)
            self.assertGreaterEqual(pin["rdram_hit_ratio"], 0.0)
            self.assertEqual(pin["sd_expert_misses"], 0)
            self.assertEqual(a["mean_pi_expert_fetches"], 24)
            self.assertLessEqual(b["mean_pi_expert_fetches"], 24)
            self.assertEqual(b["mean_sd_expert_fetches"], 0)
            self.assertLessEqual(b["p99_pi_expert_fetches"], 24)

    def test_layer_pinning_avoids_global_lru_pathology(self):
        # Four physical layers, two experts each; a 5-slot global LRU
        # cannot retain any expert across the loop, while one fixed
        # expert per layer is reused at every recurrent pass.
        events = [[(layer, expert) for layer in range(4)
                   for expert in (0, 1)] for _ in range(7)]
        lru = replay_expert_cache(
            events, experts_per_layer=32, physical_layers=4,
            rdram_slots=5, cart_slots=128, expert_bytes=297216,
            all_cart_preloaded=True)
        pinned = replay_expert_cache(
            events, experts_per_layer=32, physical_layers=4,
            rdram_slots=5, cart_slots=128, expert_bytes=297216,
            all_cart_preloaded=True,
            pinned_keys=tuple((layer, 0) for layer in range(4)))
        self.assertEqual(lru["rdram_hit_ratio"], 0)
        self.assertEqual(pinned["rdram_hit_ratio"], 0.5)
        self.assertEqual(pinned["pi_expert_fetches"], 28)
        self.assertEqual(pinned["startup_pin_prefetch_pi_bytes"], 4 * 297216)
        self.assertEqual(pinned["sd_expert_misses"], 0)

    def test_bandwidth_lower_bounds_not_observed_latency(self):
        rows = replay_expert_cache(
            [[(0, 1), (0, 2)]], experts_per_layer=32,
            physical_layers=4, rdram_slots=0, cart_slots=128,
            expert_bytes=297216, all_cart_preloaded=True)
        b = bandwidth_only_bounds(rows, head_bytes=2113536,
                                  expert_bytes=297216)
        self.assertAlmostEqual(b["mean_pi_only_floor_ms"],
                               (2113536 + 2 * 297216) / 11980)
        self.assertEqual(b["sd_hypothetical_only_ms_by_MBps"]["20.0"]["mean_ms"], 0)
        self.assertLess(b["mean_pi_only_headroom_ms_by_target"]["2.0"],
                        500.0)

    def test_invalid_geometry(self):
        with self.assertRaises(ValueError):
            ExpertLRU(-1)
        with self.assertRaises(ValueError):
            quantile([], 99)
        with self.assertRaises(ValueError):
            picked_pair(1, 1)  # would divide by zero, fail before entering replay


if __name__ == "__main__":
    unittest.main()

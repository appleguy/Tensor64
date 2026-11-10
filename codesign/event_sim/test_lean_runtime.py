"""Synthetic schedule semantics and pinned physical aggregate checks."""
import unittest
from .lean_runtime import BINS_MS, LEAN_MS, V13_FAST_MS, calibrate, fast_scenario, prefetch_curve, prefetch_prediction, simulate_ring, SLOT_BYTES

class LeanRuntimeTests(unittest.TestCase):
    def test_calibration_reproduces_observed_bins(self):
        model = calibrate()
        self.assertEqual(model['evidence'], 'EXTRAPOLATED')
        normal = model['variants'][-1]
        for actual, target in zip(normal['raw_3slot_bins_ms'], BINS_MS):
            self.assertAlmostEqual(actual, target, places=6)
        self.assertAlmostEqual(normal['raw_3slot_ms'] + normal['residual_ms'], LEAN_MS)
        self.assertEqual(model['strict_headroom_sampled_bytes'], 46384)
        self.assertAlmostEqual(model['v13_fast_fitted_ms'], V13_FAST_MS, places=6)
        self.assertAlmostEqual(fast_scenario(range(10)), LEAN_MS, places=6)

    def test_ring_and_heldout_are_not_fit(self):
        model = calibrate()
        lo, hi = sorted(x['predicted_2slot_ms'] for x in model['variants'])
        # The held-out value is intentionally not present in calibration code.
        observed = 1246.104412
        self.assertLess(lo, observed)
        self.assertGreater(hi, observed)
        self.assertAlmostEqual(lo, 1226.003002583339)
        self.assertAlmostEqual(lo - observed, -20.101409416661, places=6)

    def test_slot_constraints_increase_stalls(self):
        a = simulate_ring(2, 27, 24, 71)
        b = simulate_ring(3, 27, 24, 71)
        self.assertGreater(sum(a.periods), sum(b.periods))
        self.assertGreaterEqual(min(a.bins_ms), 0)

    def test_partial_prefetch_across_tokens_and_curve(self):
        curve = prefetch_curve()
        self.assertEqual([r['extra_bytes'] for r in curve],
                         [0, 46384, 131072, 262144, 524288, SLOT_BYTES])
        self.assertEqual(curve[-1]['required_freed_bytes'], 1332304)
        for row in curve:
            self.assertAlmostEqual(row['point_ms'], LEAN_MS, places=6)
        # A 2-slot ring is actually bandwidth/lifetime constrained in this model.
        plain = prefetch_prediction(2, 0)['point_ms']
        partial = prefetch_prediction(2, 46384)['point_ms']
        full = prefetch_prediction(2, SLOT_BYTES)['point_ms']
        self.assertLess(full, partial)
        self.assertLess(partial, plain)
        self.assertAlmostEqual(full, LEAN_MS, places=6)

    def test_chunk_overlap_preserves_producer_consumer_dag(self):
        from .cpsat_schedule import search_lean_chunk_overlap
        rows = [search_lean_chunk_overlap(x, workers=1) for x in
                ('softmax', 'activation', 'epilogue')]
        self.assertTrue(all(r['optimal'] for r in rows))
        self.assertTrue(all(r['pipeline_chunk_ms'] <= r['baseline_chunk_ms'] for r in rows))
        self.assertAlmostEqual(rows[0]['optimistic_saving_ms'], 68.88)
        self.assertAlmostEqual(rows[1]['optimistic_saving_ms'], 65.1)
        self.assertAlmostEqual(rows[2]['optimistic_saving_ms'], 25.76)

    def test_prefix_uses_real_budget(self):
        from .cpsat_schedule import CpsatError, search_lean
        with self.assertRaises(CpsatError):
            search_lean(extra_prefetch_bytes=46385, top=1)
        sol = search_lean(extra_prefetch_bytes=46384, top=1, workers=1)[0]
        self.assertEqual(sol['extra_prefetch_bytes'], 46384)
        self.assertIn('prefix0', sol['spans'])

    def test_search_strict_footprint_and_separate_resources(self):
        from .cpsat_schedule import search_lean
        sol = search_lean(top=1, time_limit_s=10, workers=1, fast=False)[0]
        self.assertTrue(sol['optimal'])
        self.assertEqual(sol['sampled_fixed_bytes'] + 3*sol['sampled_slot_bytes'], 7551096)
        self.assertEqual(set(sol['busy_ticks']), {'PI', 'CPU', 'SP_DMA', 'RSP'})
        self.assertEqual(sol['evidence'], 'SIM-UNVALIDATED')

if __name__ == '__main__': unittest.main()

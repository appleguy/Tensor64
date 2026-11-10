"""Synthetic schedule semantics and pinned physical aggregate checks."""
import unittest
from .lean_runtime import BINS_MS, LEAN_MS, V13_FAST_MS, calibrate, fast_scenario, simulate_ring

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

    def test_search_strict_footprint_and_separate_resources(self):
        from .cpsat_schedule import search_lean
        sol = search_lean(top=1, time_limit_s=10, workers=1, fast=False)[0]
        self.assertTrue(sol['optimal'])
        self.assertEqual(sol['sampled_fixed_bytes'] + 3*sol['sampled_slot_bytes'], 7551096)
        self.assertEqual(set(sol['busy_ticks']), {'PI', 'CPU', 'SP_DMA', 'RSP'})
        self.assertEqual(sol['evidence'], 'SIM-UNVALIDATED')

if __name__ == '__main__': unittest.main()

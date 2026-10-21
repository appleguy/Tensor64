#!/usr/bin/env python3
"""Host-only deterministic regression tests; no console access."""
import unittest
from rdram_cost_model import (
    RowState, decode_address, sp_dma_count_ticks, SP_DMA_1K_TICKS,
    SP_DMA_4K_TICKS, uncached_lw_ns, cpu_linefill_16b_ns,
    ticks_to_ns, report,
)

class GeometryTests(unittest.TestCase):
    def test_four_devices_two_banks_rows(self):
        self.assertEqual(decode_address(0).device, 0)
        self.assertEqual(decode_address(2 * 1024 * 1024).device, 1)
        self.assertEqual(decode_address(6 * 1024 * 1024).device, 3)
        self.assertEqual(decode_address(1 * 1024 * 1024).bank, 1)
        self.assertEqual(decode_address(2 * 1024).row, 1)
        self.assertEqual(decode_address(2 * 1024 + 42).column, 42)
        self.assertRaises(ValueError, decode_address, 8 * 1024 * 1024)
        self.assertRaises(ValueError, decode_address, -1)

    def test_independent_open_row_per_bank_and_die(self):
        s = RowState()
        self.assertIsNone(s.access(0))
        self.assertTrue(s.access(100))
        self.assertFalse(s.access(2048))
        self.assertIsNone(s.access(1 << 20))
        self.assertTrue(s.access(1 << 20 | 200))
        self.assertFalse(s.access(0))
        self.assertIsNone(s.access(2 << 20))
        self.assertIsNone(s.access(6 << 20))

class CalibrationTests(unittest.TestCase):
    def test_physical_dma_anchors(self):
        self.assertAlmostEqual(sp_dma_count_ticks(1024), SP_DMA_1K_TICKS)
        self.assertAlmostEqual(sp_dma_count_ticks(4096), SP_DMA_4K_TICKS)
        self.assertAlmostEqual(ticks_to_ns(sp_dma_count_ticks(1024)), 3366.4, delta=2)
        self.assertAlmostEqual(ticks_to_ns(sp_dma_count_ticks(4096)), 11669.33, delta=2)

    def test_reads_and_vi_effects(self):
        self.assertAlmostEqual(uncached_lw_ns(), 344.0)
        self.assertAlmostEqual(uncached_lw_ns(row_miss=True), 424.2)
        self.assertAlmostEqual(cpu_linefill_16b_ns(), 413.5)
        self.assertGreater(uncached_lw_ns(vi_on=True, framebuffer_bank=True),
                           uncached_lw_ns(vi_on=True))
        self.assertGreater(cpu_linefill_16b_ns(row_miss=True),
                           cpu_linefill_16b_ns())

    def test_classified_overlap_and_rejection(self):
        solo = sp_dma_count_ticks(1024, vi_on=True)
        self.assertAlmostEqual(sp_dma_count_ticks(1024, vi_on=True,
                               pi_concurrent="other_device") / solo, 1.04)
        self.assertAlmostEqual(sp_dma_count_ticks(1024, vi_on=True,
                               pi_concurrent="same_device_bank") / solo, 1.06)
        for kwargs in ({"pi_concurrent": "bad"},):
            with self.assertRaises(ValueError):
                sp_dma_count_ticks(1024, **kwargs)
        with self.assertRaises(ValueError):
            sp_dma_count_ticks(11)

    def test_report_fields(self):
        r = report()
        self.assertEqual(r["sp_dma_examples"]["1024"]["count_ticks"], 157.8)
        self.assertEqual(r["sp_dma_examples"]["4096"]["count_ticks"], 547.0)

if __name__ == "__main__":
    unittest.main()

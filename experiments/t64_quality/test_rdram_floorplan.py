#!/usr/bin/env python3
"""Exhaustive Unit Tests for Tensor64 RDRAM Floorplan and Buffer Lifecycles.

Verifies:
  1. Strict 64-byte, 16-byte, and 8-byte alignment constraints for all RDRAM buffers.
  2. Non-overlap of active memory buffers within each execution phase.
  3. High-water mark constraint (7.60 MB / 7,597,480 B) adherence.
  4. Automatic rejection of OOM configurations (Config B full tied head, Config C unphased).
  5. Accurate address arithmetic starting from MIPS KSEG0 base 0x80000000.
"""

from __future__ import annotations

import unittest
from pathlib import Path
import sys

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from codesign.tools.rdram_floorplan_visualizer import (
    RDRAMFloorplanEngine,
    RDRAM_BASE_ADDR,
    RDRAM_HIGH_WATER_BYTES,
    RDRAM_TOTAL_BYTES,
)


class TestRDRAMFloorplan(unittest.TestCase):
    """Test suite validating RDRAM buffer layout, alignment, and phase lifecycle."""

    def test_alignment_rules(self):
        """All buffers must strictly respect their hardware alignment (64B cache line, etc.)."""
        for config_builder in [
            lambda: RDRAMFloorplanEngine.build_config_a(),
            lambda: RDRAMFloorplanEngine.build_config_b(force_full_tied=False),
            lambda: RDRAMFloorplanEngine.build_config_c(phased_reuse=True),
        ]:
            layout = config_builder()
            for buf in layout.buffers:
                self.assertEqual(
                    buf.base_addr % buf.alignment,
                    0,
                    f"Buffer {buf.symbol} base 0x{buf.base_addr:X} not aligned to {buf.alignment}B",
                )
                self.assertGreaterEqual(
                    buf.base_addr,
                    RDRAM_BASE_ADDR,
                    f"Buffer {buf.symbol} base 0x{buf.base_addr:X} below KSEG0 base",
                )
                self.assertLess(
                    buf.end_addr,
                    RDRAM_BASE_ADDR + RDRAM_TOTAL_BYTES,
                    f"Buffer {buf.symbol} end 0x{buf.end_addr:X} overflows 8 MiB RDRAM",
                )

    def test_non_overlapping_concurrent_buffers(self):
        """Active buffers within any single execution phase must never overlap in physical address space."""
        for config_builder in [
            lambda: RDRAMFloorplanEngine.build_config_a(),
            lambda: RDRAMFloorplanEngine.build_config_b(force_full_tied=False),
            lambda: RDRAMFloorplanEngine.build_config_c(phased_reuse=True),
        ]:
            layout = config_builder()
            for phase in RDRAMFloorplanEngine.ALL_PHASES:
                active_bufs = [b for b in layout.buffers if phase in b.active_phases]
                # Sort by base address
                sorted_bufs = sorted(active_bufs, key=lambda b: b.base_addr)
                for i in range(len(sorted_bufs) - 1):
                    b1 = sorted_bufs[i]
                    b2 = sorted_bufs[i + 1]
                    # If they share an overlay group, they must NOT be concurrently active in the same phase!
                    if b1.overlay_group and b2.overlay_group and b1.overlay_group == b2.overlay_group:
                        self.fail(
                            f"Phase {phase} has two conflicting overlay buffers concurrently active: {b1.symbol} and {b2.symbol}"
                        )
                    self.assertLessEqual(
                        b1.end_addr,
                        b2.base_addr,
                        f"Collision in phase {phase}: {b1.symbol} [0x{b1.base_addr:X}-0x{b1.end_addr:X}] overlaps with {b2.symbol} [0x{b2.base_addr:X}-0x{b2.end_addr:X}]",
                    )

    def test_config_a_resident_l30(self):
        """Config A (Resident L30 Full Tied) must fit within 7.60 MB with >1 MB headroom."""
        layout = RDRAMFloorplanEngine.build_config_a()
        self.assertTrue(layout.fits_8mib)
        self.assertTrue(layout.fits_7_60mib)
        # Measured peak ~6.37 MB, dynamic peak ~6.13 MB
        self.assertGreater(layout.headroom_vs_7_60mib_bytes, 1_000_000)
        self.assertGreater(layout.headroom_vs_8mib_bytes, 1_500_000)

    def test_config_b_engram_v2_factorized(self):
        """Config B with factorized r128 head must fit within 7.60 MB with comfortable headroom."""
        layout = RDRAMFloorplanEngine.build_config_b(force_full_tied=False)
        self.assertTrue(layout.fits_8mib)
        self.assertTrue(layout.fits_7_60mib)
        self.assertIsNone(layout.oom_scenario)
        # Factorized head saves 1.59 MB vs full tied head
        self.assertGreater(layout.headroom_vs_7_60mib_bytes, 2_000_000)

    def test_config_b_rejection_of_full_tied_head(self):
        """Config B with full tied head must be rejected as an invalid OOM configuration."""
        layout = RDRAMFloorplanEngine.build_config_b(force_full_tied=True)
        self.assertFalse(layout.fits_7_60mib)
        self.assertIsNotNone(layout.oom_scenario)
        self.assertIn("OOM", layout.oom_scenario)

    def test_config_c_streamed_ffn_phased_reuse(self):
        """Config C with phased memory reuse must pass the 7.60 MB constraint."""
        layout = RDRAMFloorplanEngine.build_config_c(phased_reuse=True)
        self.assertTrue(layout.fits_8mib)
        self.assertTrue(layout.fits_7_60mib)
        self.assertIsNone(layout.oom_scenario)
        # Squeeze passes 7.60 MB constraint with >400 KB margin
        self.assertGreaterEqual(layout.headroom_vs_7_60mib_bytes, 400_000)

    def test_config_c_rejection_of_unphased_pinning(self):
        """Config C without phased reuse must be flagged as violating the 7.60 MB safety constraint."""
        layout = RDRAMFloorplanEngine.build_config_c(phased_reuse=False)
        self.assertFalse(layout.fits_7_60mib)
        self.assertIsNotNone(layout.oom_scenario)
        self.assertIn("exceeding 7.60 MiB constraint", layout.oom_scenario)

    def test_custom_architecture_parametric(self):
        """Custom architecture with 256 context and 1536 FFN must be properly synthesized."""
        from codesign.tools.rdram_floorplan_visualizer import CustomArchParams
        p = CustomArchParams(context_len=256, ffn_hidden=1536, head_type="factorized_r128")
        layout = RDRAMFloorplanEngine.build_custom_architecture(p)
        self.assertTrue(layout.fits_7_60mib)
        self.assertGreater(layout.simulated_tok_s, 1.0)
        # Verify 256 ctx KV cache
        kv_buf = next(b for b in layout.buffers if "KV Cache" in b.name)
        self.assertIn("256 Context Positions", kv_buf.name)

    def test_c_header_generation(self):
        """Emitted C header must contain valid syntax, base address defines, and static asserts."""
        import tempfile
        from codesign.tools.rdram_floorplan_visualizer import emit_c_header
        layout = RDRAMFloorplanEngine.build_config_b(force_full_tied=False)
        with tempfile.NamedTemporaryFile("w+", suffix=".h", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            emit_c_header(layout, tmp_path)
            content = tmp_path.read_text()
            self.assertIn("#define T64_ADDR_G_BOOT_VECTORS", content)
            self.assertIn("#define T64_ADDR_G_VOCAB_HEAD_WA", content)
            self.assertIn("_Static_assert(T64_PEAK_CONCURRENT_BYTES <= T64_RDRAM_HIGH_WATER_MARK_BYTES", content)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Host regression test for Engram v2 hardware/simulator bit-exact logit-CRC parity.

Guards the numerical contract between the MIPS VR4300 C kernel (t64_kv_store) and the
host bit-exact simulator (sim_e2e_v1.py):
1. Verifies that KV-store quantization uses reciprocal multiplication (val * (1.0f / scale)),
   NOT direct division (val / scale), at the exact half-integer boundary points where single-precision
   rounding diverges (Nintendo step 19 pos=28 and Water step 6 pos=13).
2. Verifies that the physical hardware capture (telemetry.sav from hw_run_engram_v2) matches
   the host simulator bit-exactly across all 5 prompts (France, Nintendo, Story, Water, Moon)
   and all 160 tokens.
"""
from __future__ import annotations

import json
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


class TestEngramV2Parity(unittest.TestCase):
    def test_kv_reciprocal_vs_division_arithmetic(self):
        """Verify the exact arithmetic sensitivity points that caused the logit-CRC mismatch.

        VR4300 t64_kv_store executes:
            float inv_vs = 1.0f / vs;
            long v_val = lrintf(vh[d] * inv_vs);
        When evaluated via direct division (vh[d] / vs), IEEE-754 single precision evaluates to
        a value strictly closer to the odd integer, causing round-half-to-even to round to -67
        and -19 instead of -68 and -18.
        """
        # Case 1: Nintendo step 18 / pos=28, Layer 2, KV-Head 1, Dim 7
        vh_nintendo = np.float32(-1.77518463)
        vs_nintendo = np.float32(0.0262990333)
        inv_vs_n = np.float32(1.0) / vs_nintendo

        div_n = np.clip(np.rint(vh_nintendo / vs_nintendo), -127, 127).astype(np.int8)
        mult_n = np.clip(np.rint(vh_nintendo * inv_vs_n), -127, 127).astype(np.int8)

        # Direct division produces -67 (the stale simulator bug)
        self.assertEqual(div_n, -67)
        # Reciprocal multiplication produces -68 (the true C kernel and hardware behavior)
        self.assertEqual(mult_n, -68)

        # Case 2: Water step 5 / pos=13, Layer 1, KV-Head 0, Dim 62
        kh_water = np.float32(-0.594927967)
        ks_water = np.float32(0.0321582668)
        inv_ks_w = np.float32(1.0) / ks_water

        div_w = np.clip(np.rint(kh_water / ks_water), -127, 127).astype(np.int8)
        mult_w = np.clip(np.rint(kh_water * inv_ks_w), -127, 127).astype(np.int8)

        # Direct division produces -19 (the stale simulator bug)
        self.assertEqual(div_w, -19)
        # Reciprocal multiplication produces -18 (the true C kernel and hardware behavior)
        self.assertEqual(mult_w, -18)

    def test_sim_source_uses_reciprocal_multiplication(self):
        """Verify that sim_e2e_v1.py adheres to the reciprocal multiplication contract."""
        sim_path = ROOT / "experiments/t64_quality/e2e_decoder_v1/sim_e2e_v1.py"
        self.assertTrue(sim_path.is_file(), f"Missing {sim_path}")
        code = sim_path.read_text()

        self.assertIn("inv_ks = f32(1.0) / ks", code)
        self.assertIn("inv_vs = f32(1.0) / vs", code)
        self.assertIn("kh * inv_ks", code)
        self.assertIn("vh * inv_vs", code)
        self.assertNotIn("kh / ks", code)
        self.assertNotIn("vh / vs", code)

    def test_hardware_sram_telemetry_bit_exact(self):
        """Verify physical hardware SRAM capture against calibrated expected simulator outputs."""
        private_dir = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L110_v1")
        sram_path = private_dir / "hw_run_engram_v2/capture/telemetry.sav"
        build_dir = private_dir / "build_v2"
        expected_path = private_dir / "sim_expected_v1.json"

        if not sram_path.is_file() or not expected_path.is_file() or not build_dir.is_dir():
            self.skipTest("Private hardware artifacts not accessible on this machine")

        import sys
        sys.path.insert(0, str(ROOT))
        from experiments.t64_quality.e2e_decoder_v1.verify_e2e_physical_sram_v1 import verify

        report = verify(
            sram_path,
            build_dir / "e2e_decoder_v1.z64",
            build_dir / "manifest.json",
            build_dir / "e2e_decoder_v1.elf",
            expected_path,
        )

        self.assertEqual(report["status"], "accepted_bit_exact")
        for p in report["prompts"]:
            self.assertTrue(p["tokens_bit_exact"], f"Prompt {p['name']} token mismatch")
            self.assertTrue(p["logit_crc_bit_exact"], f"Prompt {p['name']} logit CRC mismatch")
            self.assertIsNone(p["first_mismatch"], f"Prompt {p['name']} unexpected first_mismatch")


if __name__ == "__main__":
    unittest.main()

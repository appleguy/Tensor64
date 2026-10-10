from __future__ import annotations

import unittest
from pathlib import Path

from simulate_architectures import (
    ArchitectureSpec,
    RDRAM_USABLE_BYTES,
    SC64_STANDARD_ROM_BYTES,
    compute_b1_q14_bytes,
    compute_layer_mats,
    get_standard_candidates,
    simulate_architecture,
)


class TestSimulateArchitectures(unittest.TestCase):
    def test_layer_mats_shape(self):
        mats = compute_layer_mats(d_model=512, n_heads=8, n_kv_heads=2, head_dim=64, ffn_hidden=1408)
        self.assertEqual(mats["q_proj"], (512, 512))
        self.assertEqual(mats["k_proj"], (128, 512))
        self.assertEqual(mats["v_proj"], (128, 512))
        self.assertEqual(mats["o_proj"], (512, 512))
        self.assertEqual(mats["gate_proj"], (1408, 512))
        self.assertEqual(mats["up_proj"], (1408, 512))
        self.assertEqual(mats["down_proj"], (512, 1408))

    def test_b1_q14_bytes(self):
        # 512x512 = 262,144 elements -> 131,072 code bytes + 4,096 blocks * 2 bytes = 133,120 bytes
        b = compute_b1_q14_bytes(512, 512)
        self.assertEqual(b, 133120)

    def test_standard_candidates_simulation(self):
        candidates = get_standard_candidates()
        self.assertGreaterEqual(len(candidates), 5)

        for spec in candidates:
            metrics = simulate_architecture(spec)
            self.assertGreater(metrics.total_parameter_count, 10_000_000)
            self.assertGreater(metrics.tokens_per_second, 0.5)
            self.assertLess(metrics.tokens_per_second, 10.0)
            self.assertTrue(metrics.rdram_fits, f"{spec.name} must fit in usable RDRAM")
            self.assertGreaterEqual(metrics.rdram_headroom_bytes, 0)
            self.assertIn(metrics.bottleneck, ["PI_BUS_BOUND", "RSP_COMPUTE_BOUND", "BALANCED_PI_COMPUTE"])

    def test_moe_concept_b_fits_target_envelope(self):
        candidates = {c.concept_id: c for c in get_standard_candidates()}
        moe_b1 = simulate_architecture(candidates["concept_b_moe_16exp_top2"])
        
        # Must be in 1-2 tok/s envelope
        self.assertGreaterEqual(moe_b1.tokens_per_second, 1.0)
        self.assertLessEqual(moe_b1.tokens_per_second, 2.0)
        
        # Must fit in standard 64 MB cartridge
        self.assertLessEqual(moe_b1.cartridge_rom_bytes, SC64_STANDARD_ROM_BYTES)
        
        # Must have massive parameter count (>100M)
        self.assertGreater(moe_b1.total_parameter_count, 100_000_000)
        
        # Must have safe RDRAM headroom (>1 MB)
        self.assertGreater(moe_b1.rdram_headroom_bytes, 1024 * 1024)


if __name__ == "__main__":
    unittest.main()

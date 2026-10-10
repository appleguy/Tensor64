from __future__ import annotations

import unittest

from simulate_512mb_architectures import (
    Architecture512Spec,
    SC64_EXTENDED_ROM_BYTES,
    get_512mb_candidates,
    pack_bytes,
    simulate_512mb_architecture,
)


class TestSimulate512MBArchitectures(unittest.TestCase):
    def test_pack_bytes_scaling(self):
        # 1,000,000 parameters:
        # INT4: ~500,000 bytes code + 7,813 scale = 507,813
        self.assertAlmostEqual(pack_bytes(1_000_000, 4.0), 507_813, delta=100)
        # INT2: ~250,000 bytes code + 7,813 scale = 257,813
        self.assertAlmostEqual(pack_bytes(1_000_000, 2.0), 257_813, delta=100)
        # BitNet 1.58: ~200,000 bytes code + 7,813 scale = 207,813
        self.assertAlmostEqual(pack_bytes(1_000_000, 1.58), 207_813, delta=100)

    def test_all_512mb_candidates_fit_hardware_and_speed_envelope(self):
        candidates = get_512mb_candidates()
        self.assertEqual(len(candidates), 4)

        for spec in candidates:
            res = simulate_512mb_architecture(spec)
            # Fits in 512 MB ROM
            self.assertLessEqual(res.cartridge_rom_mb * 1024 * 1024, SC64_EXTENDED_ROM_BYTES)
            self.assertGreater(res.cartridge_rom_mb, 350.0, "Must be near ~512 MB scale")
            
            # Fits in RDRAM
            self.assertTrue(res.rdram_fits, f"{spec.name} must fit in RDRAM")
            self.assertGreaterEqual(res.rdram_headroom_kb, 0.0)

            # High parameter count (>500M params)
            self.assertGreater(res.total_params_millions, 500.0)

            # Strictly in 1.0 - 2.0 tok/s envelope
            self.assertGreaterEqual(res.tokens_per_second, 1.0)
            self.assertLessEqual(res.tokens_per_second, 2.0)

            # Bus saturation
            self.assertAlmostEqual(res.tri_engine_utilization_pi_pct, 100.0, delta=1.0)


if __name__ == "__main__":
    unittest.main()

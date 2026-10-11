from __future__ import annotations

import unittest

from poc_512mb_tri_engine import (
    BankedCartridge512MB,
    FORMATS,
    TriEnginePipelineSimulator,
    run_full_proof_of_concept,
)


class TestPoC512MBTriEngine(unittest.TestCase):
    def test_quantization_packing(self):
        test_data = [1, -1, 0, 1, -1, 0, 1, 0, -1, 1]
        for name, fmt in FORMATS.items():
            packed = fmt.pack_synthetic_weights(test_data)
            self.assertGreater(len(packed), 0)
            expected_bytes = fmt.packed_bytes(len(test_data))
            self.assertEqual(len(packed), expected_bytes)

    def test_banked_cartridge_translation(self):
        cart = BankedCartridge512MB(total_capacity_mb=512, sdram_window_mb=64)
        # Offset 0 MB -> Bank 0, physical address 0x10000000, no switch
        b0, addr0, sw0 = cart.translate_address(0)
        self.assertEqual(b0, 0)
        self.assertEqual(addr0, 0x10000000)
        self.assertFalse(sw0)

        # Offset 100 MB -> Bank 1 (offset 36 MB in bank), requires switch
        b1, addr1, sw1 = cart.translate_address(100 * 1024 * 1024)
        self.assertEqual(b1, 1)
        self.assertEqual(addr1, 0x10000000 + 36 * 1024 * 1024)
        self.assertTrue(sw1)

    def test_tri_engine_simulation(self):
        cart = BankedCartridge512MB(total_capacity_mb=512, sdram_window_mb=64)
        fmt = FORMATS["INT4"]
        sim = TriEnginePipelineSimulator(cart, fmt)

        layer_res = sim.simulate_moe_layer(d_model=512, ffn_hidden=512, num_experts=128, top_k=2)
        self.assertIn("pi_ticks", layer_res)
        self.assertIn("rsp_ticks", layer_res)
        self.assertIn("cpu_ticks", layer_res)
        self.assertIn("wall_ticks", layer_res)
        self.assertEqual(layer_res["bottleneck"], "PI_BUS_STREAMING")

    def test_full_poc_sweep_execution(self):
        report = run_full_proof_of_concept()
        self.assertIn("moe_512mb_128exp_sweep", report)
        self.assertEqual(len(report["moe_512mb_128exp_sweep"]), len(FORMATS))
        self.assertIn("engram_knowledge_bank_simulation", report)


if __name__ == "__main__":
    unittest.main()

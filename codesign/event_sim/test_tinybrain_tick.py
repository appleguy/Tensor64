import unittest

from .tinybrain_tick import EXPERT_BYTES, SD_BYTES, balanced, classify, geometry, simulate


class TinyBrainTickTest(unittest.TestCase):
    def test_packed_capacity_and_kv(self):
        self.assertEqual((EXPERT_BYTES, SD_BYTES), (297216, 297472))
        wide = geometry(384, 8)
        self.assertEqual(wide["cart_expert_bundles"], 148)
        self.assertEqual(wide["rdram_cache_expert_bundles"], 14)
        self.assertEqual(wide["int8_kv_bytes"], 1216512)
        self.assertGreater(geometry(384, 4)["cart_expert_bundles"], wide["cart_expert_bundles"])

    def test_cart_keys_are_layer_local_and_hits_precede_eviction(self):
        tokens = [[[0, 1], [0]], [[2, 1], [0]]]
        placed = list(classify(tokens, {(0, 0), (1, 0)}, 1))
        self.assertEqual(placed, [[['cart', 'sd'], ['cart']], [['sd', 'rdram'], ['cart']]])
        self.assertEqual(list(classify([[[0], [0]]], {(0, 0)}, 0)), [[['cart'], ['sd']]])

    def test_sd_refill_is_charged_in_addition_to_pi(self):
        hot = simulate(128, 8, balanced(0), "isolated_serial")
        cold = simulate(128, 8, balanced(20), "isolated_serial")
        self.assertEqual(cold["traffic"]["sd_sector_bytes"], 20 * SD_BYTES)
        self.assertEqual(cold["traffic"]["pi_bytes"], hot["traffic"]["pi_bytes"])
        self.assertGreater(cold["elapsed_ms"], hot["elapsed_ms"])

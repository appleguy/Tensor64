"""Protect the measured tile ABI, tied head and bounded buffer reuse."""
import unittest

from .pyralm_tick import Decode, TILE_BYTES, W8_BLOCK, evaluate, matrices


class PyraTickTests(unittest.TestCase):
    def test_layer12_readback_shape_and_padding(self):
        forms = matrices(12)
        self.assertEqual([m.tiles for m in forms],
                         [(16, 8), (4, 8), (4, 8), (16, 8),
                          (24, 8), (24, 8), (16, 12)])
        self.assertEqual(sum(size for m in forms for size, _ in m.slabs()), 896 * TILE_BYTES)
        self.assertEqual(W8_BLOCK, 66_048)

    def test_tied_head_and_pinned_fit(self):
        cart, _ = evaluate("cart", position=15)
        pinned, _ = evaluate("pinned", position=15)
        self.assertEqual(cart["traffic"]["w8_unique_table_bytes"], 128 * W8_BLOCK)
        self.assertEqual(cart["traffic"]["pi_bytes"],
                         cart["memory"]["cart_matrix_bytes"] + 4104)
        self.assertGreaterEqual(pinned["memory"]["rdram_headroom_bytes"], 256 * 1024)
        saved = pinned["memory"]["rdram_bytes"]["pinned_w8"]
        self.assertGreater(saved, 0)
        self.assertEqual(cart["traffic"]["pi_bytes"] - pinned["traffic"]["pi_bytes"], saved)
        self.assertEqual(cart["traffic"]["w8_head_macs"], pinned["traffic"]["w8_head_macs"])

    def test_sd_and_pi_slots_retire_after_their_consumers(self):
        report, schedule = evaluate("sd-overlap", context=128, cold_mib=6)
        decode = Decode("sd-overlap", 128, 127, 6, 16383, 65)
        decode.lower()
        by_name = {span.name: span for span in schedule.spans}
        pi = [span for span in schedule.spans if span.name.endswith(".pi")]
        sd = [span for span in schedule.spans if span.name.endswith(".sd")]
        for current, previous_reader in zip(pi[2:], decode.pi_readers):
            self.assertGreaterEqual(current.start, by_name[previous_reader].end)
        for current, previous_reader in zip(sd[2:], decode.sd_readers):
            self.assertGreaterEqual(current.start, by_name[previous_reader].end)
        for span in sd:
            self.assertGreaterEqual(by_name[span.name.removesuffix(".sd") + ".pi"].start, span.end)
        self.assertGreater(report["traffic"]["sd_sector_bytes"],
                           report["traffic"]["sd_cold_payload_bytes"])

    def test_ring_caps_attention_after_first_wrap(self):
        before, _ = evaluate(context=128, position=15)
        after, _ = evaluate(context=128, position=16)
        self.assertEqual(after["traffic"]["attention_qk_macs"] -
                         before["traffic"]["attention_qk_macs"], 19 * 8 * 64)


if __name__ == "__main__":
    unittest.main()

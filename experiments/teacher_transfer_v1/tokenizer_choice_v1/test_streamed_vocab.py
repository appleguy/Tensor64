import unittest
from n64_cost_rows import cost_from_inventory, streamed_head_layout, POLICY

class StreamedVocabTest(unittest.TestCase):
    def test_baseline_and_stream(self):
        base = cost_from_inventory('p16', 16384, 16119, 100721)
        self.assertEqual(base['rdram_requested_b'], 7579584)
        self.assertEqual(base['head_a_b'] + base['head_b_b'], 1089792)
        self.assertEqual(base['embed_rows_b'], 4456448)
        for v in (24576, 32768):
            a = streamed_head_layout('candidate', v, v-265, 150000)
            self.assertLess(a['rdram_bytes'], POLICY)
            self.assertEqual(a, streamed_head_layout('candidate', v, v-265, 150000))
            tiers = {p['id']: p['tier'] for p in a['placements']}
            self.assertEqual(tiers['head_source_asset'], 'cart_rom')
            self.assertEqual(tiers['embed_rows'], 'cart_rom')
            self.assertEqual(tiers['head_stage'], 'rdram')
            self.assertEqual(a['head_b_bytes_per_token'], v * 129 // 2)
            self.assertGreater(a['head_pi_ms'], 0)

if __name__ == '__main__': unittest.main()

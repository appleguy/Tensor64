import unittest
import assemble_matrix as matrix

class AccountingTests(unittest.TestCase):
    def row(self, rank=128, vocab=16384, placement="resident", embed="untied"):
        return matrix.make_row({"vocab":vocab,"rank":rank,"legacy_tick_ms":827.127,
            "padded_tick_ms":827.127,"required_bytes_per_token_gain_pct":0},placement,embed)

    def test_source_buffer_growth_and_dense_retained_midarrays(self):
        self.assertEqual(matrix.buffer_delta(16384,128),65536)
        self.assertEqual(matrix.buffer_delta(32768,128),262144)
        self.assertEqual(matrix.buffer_delta(16384,512),65536)
        self.assertEqual(matrix.buffer_delta(16384,192),66048)

    def test_stream_head_does_not_remove_cartridge_copy(self):
        resident=self.row()
        streamed=self.row(placement="streamed")
        self.assertEqual(resident["head_input_plus_old_body_rom_payload_bytes"],
                         streamed["head_input_plus_old_body_rom_payload_bytes"])
        self.assertEqual(streamed["head_resident_or_staged_bytes"],49536)
        self.assertEqual(streamed["streamed_head_bytes_per_generated_token"],1056768)

    def test_tying_savings_are_storage_only_and_unqualified(self):
        untied=self.row()
        tied=self.row(embed="tied")
        self.assertEqual(untied["head_input_plus_old_body_rom_payload_bytes"] -
                         tied["head_input_plus_old_body_rom_payload_bytes"],4227072)
        self.assertEqual(tied["tied_input_projection_macs_per_input_token"],65536)
        self.assertIsNone(tied["actual_linked_peak_bytes"])
        self.assertFalse(tied["physical_fit_qualified"])
        self.assertTrue(tied["tied_transpose_copy_is_not_proof_of_exact_qat_tying"])

    def test_larger_vocab_fragility_is_visible(self):
        candidate=self.row(vocab=32768)
        self.assertEqual(candidate["old_dense_anchor_plus_historical_miss_sensitivity_bytes"],8421872)
        self.assertFalse(candidate["screen_stretch"])
        self.assertFalse(candidate["screen_physical"])
        self.assertFalse(candidate["physical_fit_qualified"])

    def test_partial_scale_section_window_alignment(self):
        row=self.row(rank=192,placement="streamed")
        self.assertEqual(row["stream_window_payload_bytes"],12384)
        self.assertEqual(row["stream_window_bytes"],12416)
        self.assertEqual(row["head_resident_or_staged_bytes"],74368)
        self.assertEqual(row["streamed_window_padding_cart_bytes"],4096)

    def test_dense_untied_has_two_tables(self):
        untied=self.row(rank=512)
        tied=self.row(rank=512,embed="tied")
        self.assertEqual(untied["dense_separate_input_cart_bytes"],4227072)
        self.assertEqual(tied["tied_input_projection_macs_per_input_token"],0)
        self.assertEqual(untied["head_input_plus_old_body_rom_payload_bytes"] -
                         tied["head_input_plus_old_body_rom_payload_bytes"],4227072)

if __name__=="__main__":
    unittest.main(verbosity=2)

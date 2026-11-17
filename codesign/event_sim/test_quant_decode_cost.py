import unittest

from codesign.event_sim import checkpoint_tick as ct
from codesign.event_sim import quant_decode_cost as q


class QuantDecodeCostTest(unittest.TestCase):
    def test_anchor_matches_checkpoint_tick_floor(self):
        g = ct.load_geometries()["PleIAs/Monad"]
        row = q.price(g, "int4_8x64_tile_anchor")
        self.assertEqual(row["bytes_per_token"], ct._int4_floor_bytes(g.num_parameters))

    def test_bits_per_weight_ordering(self):
        for g in ct.load_geometries().values():
            bpw = {f: q.price(g, f)["bits_per_weight"] for f in q.FORMATS}
            self.assertLess(bpw["int4_group64"], bpw["int4_group32"])
            self.assertLess(bpw["int4_group32"], bpw["int8_per_channel"])
            self.assertLess(bpw["codebook16_row_scale"], bpw["codebook256_row_scale"])

    def test_untied_embedding_not_streamed(self):
        g = ct.load_geometries()["tiiuae/Falcon-H1-Tiny-90M-Instruct"]
        self.assertEqual(q._read_params(g), g.num_parameters - 32768 * 512)

    def test_anchor_rsp_rate_is_measured_phys(self):
        g = ct.load_geometries()["PleIAs/Monad"]
        row = q.price(g, "int4_8x64_tile_anchor")
        self.assertAlmostEqual(row["rsp_cycles_per_mac"], 62.5 / 120.662, places=3)
        self.assertEqual(row["token_ms_overlap"], max(row["pi_floor_ms"], row["decode_compute_ms"]))
        self.assertIsNone(q.price(g, "codebook16_row_scale")["decode_compute_ms"])


if __name__ == "__main__":
    unittest.main()

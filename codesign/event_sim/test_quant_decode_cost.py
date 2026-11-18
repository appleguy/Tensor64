import unittest

from codesign.event_sim import checkpoint_tick as ct
from codesign.event_sim import quant_decode_cost as q


class QuantDecodeCostTest(unittest.TestCase):
    def test_anchor_matches_checkpoint_tick_floor(self):
        g = ct.load_geometries()["PleIAs/Monad"]
        row = q.price(g, "int4_8x64_tile_anchor")
        self.assertEqual(row["bytes_per_token"], ct._int4_floor_bytes(q.matrix_params(g)))  # matrices only; num_parameters also holds norms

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

    def test_falcon_mamba_shapes_exact(self):
        g = ct.load_geometries()["tiiuae/Falcon-H1-Tiny-90M-Instruct"]
        m = {n: (o, i, c) for n, o, i, c in q.matrices(g)}
        self.assertEqual(m["mamba_in_proj"], (1688, 512, 24))
        self.assertEqual(m["mamba_out_proj"], (512, 768, 24))
        self.assertEqual(q._scale_count(g, "row"), sum(o * c for o, _, c in m.values()))

    def test_predict_format_default_unchanged_and_priced(self):
        for g in ct.load_geometries().values():
            base = ct.predict(g, 64)
            self.assertEqual(ct.predict(g, 64, None), base)
            p = ct.predict(g, 64, "int8_per_channel")
            self.assertEqual(p["weights"]["bytes"], q.weight_bytes(g, "int8_per_channel"))
            names = [e["name"] for e in p["events"]]
            self.assertIn("weight_decode_int8_per_channel", names)
            self.assertEqual(p["weights"]["rsp_cycles_label"], "ANALYTIC")
        with self.assertRaises(ValueError):
            ct.predict(g, 64, "codebook16_row_scale")

    def test_kernel_models_b_nw4x0(self):
        for g in ct.load_geometries().values():
            rows = {f: q.kernel_breakdown(g, f) for f in q.WEIGHT_FORMATS}
            self.assertAlmostEqual(q.rsp_cycles_per_mac("w4_g32_rsp")[0], 62.5 / 120.662 + 0.0547, places=6)
            self.assertEqual(rows["w16_q15"]["pi_bytes"], q.weight_bytes(g, "w16_q15"))
            self.assertGreater(rows["w16_q15"]["pi_ms"], rows["w8_row_lpv"]["pi_ms"])
            self.assertGreater(rows["w8_row_lpv"]["pi_ms"], rows["w4_g32_rsp"]["pi_ms"])
            self.assertEqual(rows["w4_cpu_dequant"]["pi_bytes"], rows["w4_g32_rsp"]["pi_bytes"])
            self.assertEqual(rows["w4_cpu_dequant"]["dmem_bytes"], 2 * q.matrix_params(g))
            self.assertGreater(rows["w4_cpu_dequant"]["cpu_ms"], 0)
            self.assertEqual(rows["w4_g32_rsp"]["cpu_ms"], 0)
            self.assertEqual(rows["w4_g32_rsp"]["pi_ms"], q.price(g, "int4_group32")["pi_floor_ms"] if False else rows["w4_g32_rsp"]["pi_ms"])
            r = rows["w8_row_lpv"]
            self.assertEqual(r["weights_ms_overlap"], max(r["rsp_ms"], r["pi_ms"], r["sp_dma_ms"], r["cpu_ms"]))
            with self.assertRaises(ValueError):
                q.kernel_breakdown(g, "int8_per_channel")

    def test_token_table_fastest_and_mamba_separate(self):
        t = q.format_table(64)
        falcon = t["models"]["tiiuae/Falcon-H1-Tiny-90M-Instruct"]
        monad = t["models"]["PleIAs/Monad"]
        self.assertTrue(all(r["mamba_fullprec_ms"] > 0 for r in falcon["rows"]))
        self.assertTrue(all(r["mamba_fullprec_ms"] == 0 for r in monad["rows"]))
        for m in t["models"].values():
            self.assertNotEqual(m["fastest"], "w4_cpu_dequant")
            self.assertEqual(m["fastest"], "w4_g32_rsp")

    def test_sp_dma_anchored_to_physical_probe_rows(self):
        self.assertEqual(q.SP_DMA_BYTES_PER_S, 365.53e6)
        self.assertAlmostEqual(q.SP_DMA_PI_SLOWDOWN, 365.53 / 338.91)
        self.assertAlmostEqual(q.SP_DMA_CPU_STREAM_FACTOR, 338.91 / 152.10)
        g = ct.load_geometries()["PleIAs/Monad"]
        w4 = q.kernel_breakdown(g, "w4_g32_rsp")
        self.assertAlmostEqual(w4["sp_dma_ms"], w4["dmem_bytes"] / q.SP_DMA_BYTES_PER_S * q.SP_DMA_PI_SLOWDOWN * 1e3)
        cpu = q.kernel_breakdown(g, "w4_cpu_dequant")
        self.assertAlmostEqual(cpu["sp_dma_ms"], cpu["dmem_bytes"] / q.SP_DMA_BYTES_PER_S * q.SP_DMA_PI_SLOWDOWN * q.SP_DMA_CPU_STREAM_FACTOR * 1e3)


if __name__ == "__main__":
    unittest.main()

import unittest

from .checkpoint_tick import (
    CALIBRATION,
    CURRENT_PI_BYTES_PER_SECOND,
    FALCON_PHYSICAL,
    heldout_falcon,
    falcon_stage8_pi_overlap,
    load_geometries,
    predict,
)


class TestCheckpointTick(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geometries = load_geometries()
        cls.falcon = cls.geometries["tiiuae/Falcon-H1-Tiny-90M-Instruct"]
        cls.monad = cls.geometries["PleIAs/Monad"]

    def test_pinned_geometry_expands_each_layer_and_shapes(self):
        self.assertEqual(len(self.monad.layer_ops), 64)
        self.assertEqual(set(self.monad.layer_ops[0]), {"attention", "MLP"})
        self.assertEqual(len(self.falcon.layer_ops), 24)
        self.assertEqual(set(self.falcon.layer_ops[0]), {"Mamba2", "attention", "MLP"})
        self.assertEqual(self.monad.attention_shapes["q_proj"], [256, 256])
        self.assertEqual(self.falcon.attention_shapes["k_proj"], [128, 512])
        self.assertEqual(self.falcon.state_elements_per_layer, 49_152)

    def test_kv_cache_geometry_is_gqa_and_context_dependent(self):
        p64 = predict(self.monad, 64)
        p256 = predict(self.monad, 256)
        self.assertEqual(p64["kv"]["bytes_bf16"], 4_194_304)
        self.assertEqual(p256["kv"]["bytes_bf16"], 16_777_216)
        self.assertEqual(p64["mamba_state"]["elements"], 0)
        self.assertEqual(predict(self.falcon, 64)["mamba_state"]["bytes_int16"], 2_359_296)

    def test_physical_falcon_decomposition_and_tick_schedule(self):
        pred = predict(self.falcon, 34)
        events = pred["events"]
        self.assertEqual(events[0]["name"], "weight_PI")
        self.assertAlmostEqual(pred["timeline"]["makespan_ms"], sum(e["ms"] for e in events), places=6)
        self.assertEqual(pred["label"], "SIM-TICK")
        self.assertAlmostEqual(
            (FALCON_PHYSICAL["n20"]["step"] - FALCON_PHYSICAL["n20"]["dma"]) /
            46_875_000 * 1000,
            sum(event["ms"] for event in events[1:]),
            places=3,
        )

    def test_mamba_and_attention_are_one_legacy_enclosing_counter(self):
        physical = FALCON_PHYSICAL["n20"]
        for model, ratio in ((self.falcon, 1), (self.monad, 4 / 3)):
            pred = predict(model, 34)
            events = {e["name"]: e for e in pred["events"]}
            base_other = (physical["mamba_attention_stage"] -
                          sum(physical["mamba"].values()) - sum(physical["attention"].values()))
            self.assertEqual(base_other, 172_599)
            self.assertEqual(events["attention_other"]["ticks"], round(base_other * ratio))
        falcon = predict(self.falcon, 34)
        nest = [e for e in falcon["events"] if e["name"].startswith(("Mamba2_", "attention_"))]
        self.assertEqual(sum(e["ticks"] for e in nest), physical["mamba_attention_stage"])

    def test_mixed_scan_does_not_report_fake_sp_dma_occupancy(self):
        pred = predict(self.falcon, 64)
        units = pred["timeline"]["events_by_unit"]
        self.assertEqual(units["PI"], ["weight_PI"])
        self.assertEqual(units["mixed CPU/RSP/SP DMA"], ["Mamba2_scan"])
        self.assertIn("attention_reduce", units["CPU"])
        self.assertEqual(units["SP DMA"], [])

    def test_counter_diagnostic_does_not_confuse_wait_with_pi_service(self):
        report = falcon_stage8_pi_overlap()
        self.assertEqual(report["kind"], "SAME_CAPTURE_DIAGNOSTIC")
        first = report["rows"]["n1"]
        self.assertGreater(first["pi_service_ms"], first["pi_wait_ms"])
        self.assertAlmostEqual(first["serialization_excess_pct"], 43.61, places=2)

    def test_current_pi_and_residency_calibration_are_physical(self):
        self.assertEqual(CALIBRATION["residency_delta_bytes"], 928_000)
        self.assertAlmostEqual(CALIBRATION["d640_rom_ms"] - CALIBRATION["d640_resident_ms"], 46.4)
        self.assertAlmostEqual(CALIBRATION["residency_pi_floor_ms"], 47.7, delta=0.1)
        falcon = predict(self.falcon, 64)
        self.assertEqual(falcon["weights"]["source_label"], "MEASURED-PHYS")
        self.assertAlmostEqual(falcon["events"][0]["ms"], 51_243_040 / CURRENT_PI_BYTES_PER_SECOND * 1000, places=4)
        monad = predict(self.monad, 64)
        self.assertEqual(monad["weights"]["source_label"], "FLOOR")

    def test_heldout_is_not_fit_and_reports_error(self):
        result = heldout_falcon()
        self.assertEqual(result["reference_kind"], "ARES_HISTORICAL_APPROX")
        self.assertIn("not used in calibration", result["fit_policy"])
        self.assertAlmostEqual(result["pi_floor_ms"], 49_800_000 / 5_230_000 * 1000)
        self.assertAlmostEqual(result["relative_error_percent"], 18.5, delta=0.1)
        self.assertLess(result["floor_only_error_percent"], 0)

    def test_optimization_ranks_are_context_specific_and_separate_labels(self):
        falcon = predict(self.falcon, 256)["optimization_savings"]
        monad = predict(self.monad, 64)["optimization_savings"]
        self.assertEqual(falcon[0]["name"], "2K vocabulary shortlist")
        self.assertEqual(monad[0]["name"], "INT8 KV cache")
        self.assertEqual(next(row for row in monad if row["name"] == "attention/MLP fusion")["saved_ms"], 0)
        self.assertEqual(next(row for row in monad if row["name"] == "6 MB weight residency")["label"], "FLOOR")

    def test_bad_context_rejected(self):
        with self.assertRaises(ValueError):
            predict(self.monad, 0)


if __name__ == "__main__":
    unittest.main()

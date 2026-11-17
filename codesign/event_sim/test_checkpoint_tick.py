import unittest

from .checkpoint_tick import (
    CALIBRATION,
    CURRENT_PI_BYTES_PER_SECOND,
    FALCON_PHYSICAL,
    heldout_falcon,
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

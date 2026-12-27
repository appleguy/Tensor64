import unittest

from .tinybrain_replay import classify_cases
from .tinybrain_tick import EXPERT_BYTES, SD_BYTES, balanced, classify, geometry, holdout_routes, simulate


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

    def test_schedule_charges_each_expert_at_its_actual_source_after_routing(self):
        routes = [("sd", "rdram", "cart", "sd")] + balanced(0)[1:]
        for mode in ("isolated_serial", "concurrent"):
            metrics, schedule = simulate(512, 4, routes, mode, return_schedule=True)
            router = schedule.span("L00.router")
            spans = [span for span in schedule.spans if span.name.startswith("L00.expert")]
            self.assertTrue(all(span.start >= router.end for span in spans))
            self.assertEqual(metrics["traffic"]["sd_sector_bytes"], 2 * SD_BYTES)
            self.assertTrue(all("pi" not in span.resources for span in spans
                                if span.name.startswith("L00.expert1.")))
            for expert in (0, 3):
                refill = schedule.span(f"L00.expert{expert}.sd")
                fetch = schedule.span(f"L00.expert{expert}.gate.0.pi")
                self.assertGreaterEqual(fetch.start, refill.end)
                self.assertEqual("cart" in refill.resources, mode == "isolated_serial")
            self.assertEqual(metrics, simulate(512, 4, routes, mode))

    def test_holdout_does_not_pin_own_decode_and_keeps_prompt_cache(self):
        routes = [[0, 1, 2, 3]] * 12
        other = [[4, 5, 6, 7]] * 12
        held = [
            {"id": "a", "prompt_tokens": 2, "generated_tokens": 1, "routes": [routes, routes, other]},
            {"id": "b", "prompt_tokens": 1, "generated_tokens": 1, "routes": [other]},
        ]
        case_id, first, (positions,) = next(holdout_routes(held, 1, (48,)))
        self.assertEqual((case_id, first, len(positions)), ("a", 1, 2))
        self.assertEqual(positions[0][0], ["sd"] * 4)
        self.assertEqual(positions[1][0], ["rdram"] * 4)

    def test_complete_trace_preserves_every_prediction(self):
        routes = [[32, 33, 34, 35]] * 12
        other = [[0, 1, 2, 3]] * 12
        records = [
            {"id": "a", "prompt_tokens": 2, "generated_tokens": 200, "top4": [routes] * 201},
            {"id": "b", "prompt_tokens": 1, "generated_tokens": 195, "top4": [other] * 195},
        ]
        observed = classify_cases(records, 384, 4)
        self.assertEqual(len(observed), 395)
        self.assertEqual(observed[199][-1], ["sd"] * 4)
        self.assertEqual(observed[200][0], ["cart"] * 4)
        with self.assertRaisesRegex(ValueError, "expected 395 observed steps"):
            classify_cases([records[0], dict(records[1], generated_tokens=194)], 384, 4)

    def test_pin_placement_uses_only_other_prompts_and_separate_tiers(self):
        rows = [dict(id=name, prompt_tokens=1, generated_tokens=1, routes=[[ids] * 12])
                for name, ids in [("test", [0, 1, 2, 35]), ("train", [0, 1, 2, 3])]]
        _, _, (tiers,) = next(holdout_routes(rows, 2, (1,), policy="pin"))
        self.assertEqual(tiers[0][0], ["rdram", "cart", "cart", "sd"])
        self.assertEqual(tiers[0][1], ["sd"] * 4)
        self.assertGreaterEqual(geometry(128, 8)["pi_buffers"], 2 * 66048)

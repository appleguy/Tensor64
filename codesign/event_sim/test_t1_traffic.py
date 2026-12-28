import unittest

from codesign.event_sim.t1_traffic import console_prefix, layout, model_geometry, rate_to_budget, replay


def route(experts=(0, 1, 2, 3)):
    return [list(experts) for _ in range(12)]


def case(prompt, predictions, rows):
    return dict(case="test", prompt=prompt, predictions=predictions, routes=rows)


class TrafficTest(unittest.TestCase):
    def test_parameter_count_and_packing(self):
        mixed = layout("mixed")
        params = sum(b.rows * b.cols for b in mixed.fixed)
        params += 24 * sum(b.rows * b.cols for l in range(12) for b in mixed.expert(l))
        self.assertEqual(params, 371_436_288)
        geometry = model_geometry(mixed, 48, 3)
        self.assertEqual(geometry["fp16_kv_B"], 1_572_864)
        self.assertEqual(geometry["retained_head_bands"], 39)
        self.assertEqual(geometry["expert_media_B_by_layer"][0], 1518 * 512)
        self.assertEqual(geometry["expert_media_B_by_layer"][1], 1332 * 512)

    def test_prefill_first_answer_and_local_dedup(self):
        result = replay([case([4, 7, 9], [21, 1], [route()] * 4)], kind="mixed", tile=2)
        pos = result["requests"][0]["positions"]
        self.assertEqual(result["cohort"], dict(requests=1, prompt_ids=3, later=1,
                                               predictions=2, beyond_c128=0))
        self.assertEqual(pos["prefill:0"]["head"]["pi_B"], 0)
        self.assertEqual(pos["prefill:2"]["head"]["pi_B"], 16_384 * 630)
        self.assertEqual(pos["later:1"]["embedding"]["pi_B"], 630)
        self.assertEqual(pos["prefill:0"]["experts"]["expert_accesses"], 48)
        self.assertEqual(pos["prefill:2"]["experts"]["sd_distinct_B"], 0)
        self.assertTrue(pos["prefill:2"]["experts"]["sd_B"])

    def test_admission_keeps_pi_and_payload_independent(self):
        tape = [case([4], [20, 21, 22], [route()] * 3)]
        frequent = replay(tape, kind="mixed", cache_policy="frequent")
        lru = replay(tape, kind="mixed")
        def later(result, field):
            return result["stages"]["later"]["experts"][field]
        self.assertLess(later(frequent, "sd_B"), later(lru, "sd_B"))
        self.assertEqual(later(lru, "expert_hits"), 0)
        self.assertEqual(later(lru, "sd_B"), 2 * 35_020_800)
        self.assertEqual(later(frequent, "pi_B"), later(lru, "pi_B"))
        self.assertEqual(later(frequent, "sd_compulsory_B"), 0)

    def test_final_row_keeps_last_layer_kv_and_prediction(self):
        tape = [case([4, 4, 7], [18, 1], [route()] * 4)]
        dense = replay(tape, kind="mixed", tile=2)
        pruned = replay(tape, kind="mixed", tile=2, final_row_only=True)
        self.assertEqual(dense["stages"]["later"]["head"], pruned["stages"]["later"]["head"])
        first = pruned["requests"][0]["positions"]["prefill:0"]
        model = layout("mixed")
        self.assertEqual(first["attention"]["pi_B"], 11 * sum(b.payload for b in model.attention)
                         + sum(b.payload for b in model.attention if b.name in ("k", "v")))
        self.assertEqual(first["embedding"]["pi_B"], model.head.row)
        self.assertEqual(first["expert_layers"][-1]["pi_B"], 0)

    def test_validates_shape_cap_and_eos(self):
        for fixture in (case([4], [1, 5], [route()] * 2),
                        case([4] * 128, [1], [route()] * 128),
                        case([4], [1], [route((1, 1, 2, 3))])):
            with self.assertRaises(ValueError):
                replay([fixture], kind="mixed")

    def test_saved_tail_is_separate_from_console_prefix(self):
        tape = [case([4] * 127, [8, 1], [route()] * 128)]
        shadow = replay(tape, kind="mixed", traffic_only_beyond_cap=True)
        deployment = replay(console_prefix(tape), kind="mixed")
        self.assertEqual(shadow["cohort"]["beyond_c128"], 1)
        self.assertEqual(shadow["cohort"]["later"], 1)
        self.assertEqual(deployment["cohort"]["later"], 0)
        self.assertEqual(shadow["prices"]["prefill"], deployment["prices"]["prefill"])

    def test_required_sd_rate_respects_pi_floor(self):
        self.assertEqual(rate_to_budget([(800, 0.5)], 0.75, 1, 1.25), 800)
        self.assertIsNone(rate_to_budget([(800, 0.5)], 0.75, 1, 0.75))


if __name__ == "__main__":
    unittest.main()

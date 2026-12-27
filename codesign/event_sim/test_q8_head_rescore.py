import unittest

from .q8_head_rescore import BANDS, LinkedSelection, _head_schedule, estimate


class HeadRescore(unittest.TestCase):
    def setUp(self):
        self.steps = [
            {"name": "same", "step": 0, "ids": [1, 7, 8, 16], "gap": .1, "native_id": 7},
            {"name": "split", "step": 1, "ids": [1, 17, 32, 31999], "gap": .4, "native_id": 32},
        ]

    def test_gap_is_inclusive_and_global_scan_work_is_always_charged(self):
        plan = estimate(self.steps, gap_threshold=.1)
        fixed = plan["arms"]["top2"]
        gated = plan["arms"]["gap_top2"]
        self.assertEqual(plan["vector_prep_count"], 22470)
        self.assertEqual(plan["scan_pi_bytes"], 26112000)
        self.assertEqual(fixed["serial_count"], gated["serial_count"])
        self.assertEqual(gated["triggered"], 1)
        self.assertEqual(gated["steps"][1]["known_tail_count"], (2, 3))
        self.assertEqual(gated["native_covered"], 1)
        self.assertEqual(plan["arms"]["top4"]["native_covered"], 2)

    def test_grouped_pi_and_native_operation_counts(self):
        result = estimate(self.steps)
        first, second = result["arms"]["top2"]["steps"]
        self.assertEqual((first["groups"], first["pi_requests"], first["pi_count"]),
                         ([0], 2, 6355))
        self.assertEqual((second["group_payload_bytes"], second["pi_count"]), (13056, 12710))
        self.assertEqual(first["native_dot_ops"], {"mul_s": 1584, "add_s": 1728, "cvt_s_w": 1536})
        self.assertEqual(result["arms"]["top4"]["max_group_payload_bytes"], 26112)

    def test_sd_rounding_and_retained_placement(self):
        sd = estimate(self.steps, placement="sd")["arms"]["top4"]["steps"][0]
        self.assertEqual((sd["sd_sectors"], sd["sd_requests"], sd["sd_wall_count"]),
                         (39, 2, None))
        retained = estimate(self.steps, placement="retained")["arms"]["top4"]["steps"][0]
        self.assertEqual((retained["pi_count"], retained["sd_sectors"]), (0, 0))
        self.assertEqual(retained["group_payload_bytes"], sd["group_payload_bytes"])

    def test_bad_ranked_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            estimate([{"ids": [0, 0, 1, 2], "gap": .1}])

    def test_actual_native_rescored_winner_is_separate_from_coverage(self):
        steps = [
            {**self.steps[0], "rescore2_id": 1, "rescore4_id": 7},
            {**self.steps[1], "rescore2_id": 17, "rescore4_id": 32},
        ]
        arms = estimate(steps)["arms"]
        self.assertEqual((arms["top2"]["native_covered"], arms["top2"]["matched_winners"]), (1, 0))
        self.assertEqual((arms["top4"]["fixes"], arms["gap_top2"]["matched_winners"]), (2, 0))
        self.assertEqual(arms["gap_top2"]["steps"][1]["selected_id"], 1)

    def test_linked_gate_uses_binary32_threshold_and_is_fixed(self):
        linked = LinkedSelection((635, 635), (900, 1200), (4, 8), (8, 16), (3, 4))
        steps = [{**self.steps[0], "gap": .0500000001}, {**self.steps[1], "gap": .05000001}]
        plan = estimate(steps, linked_selection=linked)
        self.assertEqual(set(plan["arms"]), {"top2", "gap_top2"})
        self.assertEqual(plan["arms"]["gap_top2"]["triggered"], 1)
        self.assertEqual(plan["arms"]["gap_top2"]["steps"][1]["known_tail_count"], (3, 4))
        with self.assertRaises(ValueError):
            estimate(steps, gap_threshold=.1, linked_selection=linked)

    def test_linked_merge_follows_local_scan_except_on_seed_band(self):
        linked = LinkedSelection((635, 635), (640, 640), (0, 0), (20, 20), (2, 2))
        plan = _head_schedule((90, 90), 100, 7, 2, linked)
        self.assertEqual(plan["merge_count"], (249 * 20, 249 * 20))
        self.assertEqual(plan["serial_count"], (7 + BANDS * 195 + 249 * 20,) * 2)
        self.assertEqual(plan["ideal_overlap_count"], (7 + 100 + 100 + 249 * 115,) * 2)

    def test_measured_selector_is_serial_only_and_includes_gate(self):
        linked = LinkedSelection((451, 451), (705, 705), (5, 5), (7, 7), (6, 8))
        baseline = estimate(self.steps, linked_selection=linked)["arms"]["gap_top2"]
        arm = estimate(
            self.steps, linked_selection=linked, measured_selection_fixture="scrambled",
        )["arms"]["gap_top2"]
        measured = arm.pop("measured_selection_serial")
        self.assertEqual(arm, baseline)
        self.assertEqual(measured["fallback_mean_count"], (0, 0))
        self.assertEqual(measured["increment_mean_count"], (61117.5, 61117.5))
        triggering = [{**self.steps[0], "gap": .05}]
        arms = estimate(
            triggering, linked_selection=linked, measured_selection_fixture="ascending",
        )["arms"]
        self.assertEqual(arms["top2"]["measured_selection_serial"],
                         arms["gap_top2"]["measured_selection_serial"])

import unittest

from .q8_head_rescore import estimate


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

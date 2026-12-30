import json
import os
from pathlib import Path
import unittest

from .cart_pending import PendingScore, score_pending, service_overlap
from .verify_schedule import Interval


def bypass_group():
    return {
        "id": "fixture",
        "requests": [{"pi_bytes": 64}] * 3,
        "actions": [
            (0, "SD_ISSUE", 0, 0), (1, "SD_ISSUE", 1, 1),
            (0, "SD_READY", 0, 0), (0, "PI_ISSUE", 0, 0), (0, "PI_JOIN_RESTORE", 0, 0),
            (2, "SD_ISSUE", 0, 0),
            (1, "SD_READY", 1, 1), (1, "PI_ISSUE", 1, 1),
            (0, "USE", 0, 0), (0, "RELEASE", 0, 0),
            (1, "PI_JOIN_RESTORE", 1, 1), (1, "USE", 1, 1), (1, "RELEASE", 1, 1),
            (2, "SD_READY", 0, 0), (2, "PI_ISSUE", 0, 0), (2, "PI_JOIN_RESTORE", 0, 0),
            (2, "USE", 0, 0), (2, "RELEASE", 0, 0),
        ],
    }


def bank_for(address):
    return address >> 8


class CartPendingTest(unittest.TestCase):
    def test_service_overlap_counts_only_simultaneous_service(self):
        sd = [(Interval(0, 8), 0), (Interval(12, 18), 1), (Interval(20, 25), 0)]
        pi = [(Interval(8, 13), 1), (Interval(15, 23), 0), (Interval(25, 28), 1)]
        self.assertEqual(service_overlap(sd, pi), {(1, 1): 1, (1, 0): 3, (0, 0): 3})
        self.assertEqual(service_overlap(sd, []), {})
        self.assertEqual(service_overlap(sd, [(Interval(14, 14), 0)]), {})

    def test_service_overlap_rejects_overlapping_or_unordered_rail(self):
        for second in (Interval(0, 1), Interval(3, 6)):
            with self.assertRaisesRegex(ValueError, "ordered and non-overlapping"):
                service_overlap([], [(Interval(2, 4), 0), (second, 1)])
        with self.assertRaisesRegex(ValueError, "invalid service interval"):
            service_overlap([(Interval(4, 3), 0)], [])

    def test_bank_rule_and_cart_reuse_after_join(self):
        group = bypass_group()
        same = score_pending([group], [0x1000, 0x1080], bank_for)
        split = score_pending([group], [0x1000, 0x1100], bank_for)
        self.assertEqual(same, PendingScore(3, 192, 2, 2, 2, 0))
        self.assertEqual(split, PendingScore(3, 192, 2, 0, 0, 2))
        self.assertLess(split.tie_break, same.tie_break)

    def test_switches_include_boundary_between_groups(self):
        group = bypass_group()
        group["requests"] = group["requests"][:2]
        group["actions"] = [action for action in group["actions"] if action[0] < 2]
        result = score_pending([group, group], [0x1000, 0x1100], bank_for)
        self.assertEqual(result.adjacent_bank_switches, 3)

    def test_rejects_invalid_page_order_and_physical_alias(self):
        group = bypass_group()
        with self.assertRaisesRegex(ValueError, "overlaps a live cart extent"):
            score_pending([group], [0x1000, 0x1020], bank_for)
        group["actions"][1] = (1, "SD_ISSUE", 0, 1)
        with self.assertRaisesRegex(ValueError, "invalid rolling page order"):
            score_pending([group], [0x1000, 0x1100], bank_for)

    def test_rejects_overwrite_before_cart_join_or_ram_release(self):
        group = bypass_group()
        actions = group["actions"]
        actions[4], actions[5] = actions[5], actions[4]
        with self.assertRaisesRegex(ValueError, "overwrite of a live cart page"):
            score_pending([group], [0x1000, 0x1100], bank_for)
        group = bypass_group()
        group["actions"][7] = (1, "PI_ISSUE", 1, 0)
        with self.assertRaisesRegex(ValueError, "overwrite of a live RAM landing"):
            score_pending([group], [0x1000, 0x1100], bank_for)

    def test_rejects_pi_before_ready_and_missing_release(self):
        group = bypass_group()
        group["actions"].pop(2)
        with self.assertRaisesRegex(ValueError, "PI requires a ready cart page"):
            score_pending([group], [0x1000, 0x1100], bank_for)
        group = bypass_group()
        group["actions"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete group"):
            score_pending([group], [0x1000, 0x1100], bank_for)

    @unittest.skipUnless(os.getenv("T64_MATRIX_CAPTURE"), "optional physical capture")
    def test_sealed_b18_first_warm(self):
        root = Path(os.environ["T64_MATRIX_CAPTURE"])
        plan = json.loads((root / "token-matrix/solve/whole-schedule.json").read_text())
        data = json.loads((root / "WHOLE-TOKEN-MATRIX-SIM-SCORE.json").read_text())
        run = data["arms"][1]["result"]
        templates = {group["id"]: group for group in plan["groups"]}
        groups = [templates[f"experts.{wave['layer']}.bypass"]
                  for wave in run["waves"] if wave["phase"] == 2
                  for _ in range(wave["bypass"].bit_count())]
        self.assertEqual(len(groups), 42)
        baseline = [0x12000800, 0x12008800, 0x12010800, 0x12018800]
        alternate = [0x12000800, 0x107C0800, 0x12008800, 0x107C8800]

        def image_c_bank(address):
            return (address >> 24) & 3

        self.assertEqual(score_pending(groups, baseline, image_c_bank),
                         PendingScore(1176, 30781440, 3276, 3276, 1134, 0))
        self.assertEqual(score_pending(groups, alternate, image_c_bank),
                         PendingScore(1176, 30781440, 3276, 1092, 0, 1175))


if __name__ == "__main__":
    unittest.main()

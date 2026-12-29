import json
import os
from pathlib import Path
import unittest

from .cart_candidates import PageShape, rank_layouts


def read(relative):
    return json.loads((Path(os.environ["T64_MATRIX_CAPTURE"]) / relative).read_text())


def synthetic_group():
    return {
        "requests": [{"pi_bytes": n} for n in (64, 40, 64)],
        "actions": [
            (0, "SD_ISSUE", 0, 0), (1, "SD_ISSUE", 1, 0),
            (0, "SD_READY", 0, 0), (0, "PI_ISSUE", 0, 0), (0, "PI_JOIN_RESTORE", 0, 0),
            (2, "SD_ISSUE", 0, 0), (0, "USE", 0, 0), (0, "RELEASE", 0, 0),
            (1, "SD_READY", 1, 0), (1, "PI_ISSUE", 1, 0), (1, "PI_JOIN_RESTORE", 1, 0),
            (1, "USE", 1, 0), (1, "RELEASE", 1, 0),
            (2, "SD_READY", 0, 0), (2, "PI_ISSUE", 0, 0), (2, "PI_JOIN_RESTORE", 0, 0),
            (2, "USE", 0, 0), (2, "RELEASE", 0, 0),
        ],
    }


class CartCandidatesTest(unittest.TestCase):
    @unittest.skipUnless(os.getenv("T64_MATRIX_CAPTURE"), "optional physical capture")
    def test_first_warm_recovers_incumbent_and_both_bank_orders(self):
        data = read("console-intervals/cart-inputs.json")
        plan = read("token-matrix/solve/whole-schedule.json")
        score = read("WHOLE-TOKEN-MATRIX-SIM-SCORE.json")["arms"][1]["result"]
        templates = {group["id"]: group for group in plan["groups"]}
        groups = [templates[f"experts.{wave['layer']}.bypass"]
                  for wave in score["waves"] if wave["phase"] == 2
                  for _ in range(wave["bypass"].bit_count())]
        shape = PageShape(data["max_bytes"], data["alignment"], data["guard_before"], data["guard_after"])
        original = tuple(data["baseline"])
        alternate = tuple(data["alternative"])
        swapped = alternate[1], alternate[0], alternate[3], alternate[2]
        free = [shape.guarded(page) for page in original] + data["conditional_exclusions"]
        slots = read("token-matrix/solve/placement.json")["placement"]["slots"]
        excluded = [slot["allocation"] for slot in slots] + [
            (0x108007FC, 0x11B3BA04), (0x122007FC, 0x12D94804), (0x1FFF0800, 0x1FFF0C00),
        ]
        result = rank_layouts(groups, free=free, excluded=excluded, shapes=(shape,) * 4,
                              bank_for=lambda address: (address >> 24) & 3, original=original)
        self.assertTrue(result.complete)
        self.assertEqual(len(result.layouts), 360)
        by_pages = {row.pages: row.score for row in result.layouts}
        self.assertEqual(by_pages[original].tie_break, (1134, 3276))
        for pages in (alternate, swapped):
            self.assertEqual(by_pages[pages].tie_break, (0, 1092))
        self.assertEqual(result.layouts[0].score.tie_break, (0, 1092))
        self.assertTrue(all(row.score.pending_pairs == 3276 for row in result.layouts))

    def test_changed_shape_respects_asymmetric_guards_and_aligned_payloads(self):
        shapes = (PageShape(68, 32, 5, 3), PageShape(41, 16, 2, 7))
        free = [(0xF1, 0x1A0), (0x201, 0x2C0)]
        excluded = [(0x148, 0x160)]
        result = rank_layouts([synthetic_group()], free=free, excluded=excluded, shapes=shapes,
                              bank_for=lambda address: address >> 9, original=(0x100, 0x220))
        self.assertTrue(result.complete)
        pages = {row.pages for row in result.layouts}
        self.assertIn((0x100, 0x220), pages)
        self.assertIn((0x220, 0x100), pages)
        self.assertIn((0x220, 0x270), pages)
        self.assertNotIn((0x220, 0x260), pages)
        self.assertTrue(all(p0 != 0x160 and p1 != 0x160 for p0, p1 in pages))
        self.assertEqual(result.layouts[0].score.tie_break, (0, 0))
        for p0, p1 in pages:
            (lo0, hi0), (lo1, hi1) = shapes[0].guarded(p0), shapes[1].guarded(p1)
            self.assertTrue(hi0 <= lo1 or hi1 <= lo0)

    def test_bank_reduction_matches_full_domain_with_fragmentation(self):
        args = dict(free=[(0,256), (256,512), (512,768)], excluded=[(160,208),(480,620)],
                    shapes=(PageShape(64,32,2,2),)*2, bank_for=lambda a:a//256,
                    original=(32,288))
        full = rank_layouts([synthetic_group()], **args)
        reduced = rank_layouts([synthetic_group()], **args, bank_bytes=256)
        self.assertTrue(full.complete and reduced.complete)
        self.assertLess(len(reduced.layouts),len(full.layouts))
        def patterns(search):
            return {(tuple(a//256 for a in entry.pages),entry.score) for entry in search.layouts}
        self.assertEqual(patterns(reduced), patterns(full))
        with self.assertRaisesRegex(ValueError, "bank boundaries"):
            rank_layouts([synthetic_group()], **(args | {"free":[(0,768)]}), bank_bytes=256)

    def test_same_geometry_scores_different_actual_pending_orders(self):
        group = synthetic_group()
        serial = dict(group, actions=sorted(group["actions"], key=lambda action: action[0]))
        options = dict(free=[(0, 256)], excluded=[], shapes=(PageShape(64, 64),) * 2,
                       bank_for=lambda _: 0, original=(0, 64))
        rolling_result = rank_layouts([group], **options)
        serial_result = rank_layouts([serial], **options)
        self.assertEqual([row.pages for row in rolling_result.layouts],
                         [row.pages for row in serial_result.layouts])
        self.assertEqual(rolling_result.layouts[0].score.tie_break, (2, 2))
        self.assertEqual(serial_result.layouts[0].score.tie_break, (0, 0))

    def test_bounded_search_keeps_original_and_reports_incompleteness(self):
        args = dict(free=[(0, 2048)], excluded=[], shapes=(PageShape(64, 32), PageShape(64, 32)),
                    bank_for=lambda address: address >> 8, original=(1024, 1536), max_nodes=2)
        result = rank_layouts([synthetic_group()], **args)
        self.assertEqual(result.examined_nodes, 2)
        self.assertFalse(result.complete)
        self.assertEqual([row.pages for row in result.layouts], [(1024, 1536)])

    def test_invalid_original_free_intervals_and_too_small_shape_rejected(self):
        args = dict(free=[(0, 1024)], excluded=[], shapes=(PageShape(64, 32, 4, 4),) * 2,
                    bank_for=lambda address: address >> 8, original=(128, 256))
        with self.assertRaisesRegex(ValueError, "outside available space"):
            rank_layouts([synthetic_group()], **(args | {"excluded": [(124, 128)]}))
        with self.assertRaisesRegex(ValueError, "guarded page extents overlap"):
            rank_layouts([synthetic_group()], **(args | {"original": (128, 192)}))
        with self.assertRaisesRegex(ValueError, "free intervals must be disjoint"):
            rank_layouts([synthetic_group()], **(args | {"free": [(0, 1024), (800, 2048)]}))
        with self.assertRaisesRegex(ValueError, "exceeds its logical page"):
            rank_layouts([synthetic_group()], **(args | {"shapes": (PageShape(63, 32), args["shapes"][1])}))


if __name__ == "__main__":
    unittest.main()

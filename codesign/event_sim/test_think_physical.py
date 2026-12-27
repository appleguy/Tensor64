"""Small regressions for the matched Think physical replay."""
import unittest

from .cart_regions import PAGE
from .sc64_tail.bank_score import ARMS, plan
from .think_physical import (
    CONTROL, SELECTED, Job, Replay, cart_offsets, matched_profiles, page_splits,
    pool_profile, priced_tasks, project, region_map, replay_sections, router_sections,
)
from .tinybrain_tick import EXPERTS, LAYERS, decode_tasks


class ThinkPhysicalTest(unittest.TestCase):
    def test_match_keeps_envelope_gaps_and_window_positions(self):
        cases, runs = [], []
        for arm in ARMS:
            parts = int(arm[1])
            sizes = plan(parts)
            dat, dma, jobs = [], [], []
            cursor = 0
            for index, size in enumerate(sizes):
                gap = 0 if index == 0 else 320
                start = cursor + gap
                cursor = start + size * 320 + 320
                dat.append([start, cursor - 320])
                dma.append([start + 320, cursor])
                jobs.append(dict(job=index, dat_ns=size * 320, dma_ns=size * 320, gap_ns=gap))
            cases.append(dict(case=arm,
                              layout=dict(bank=2 if arm[0] == "d" else 0, jobs=len(sizes),
                                          sectors_per_window=sizes[:len(sizes)//3]),
                              trace=dict(lost=False, full=False, problems=[], jobs=jobs,
                                         dat=dict(pulses_ns=dat), dma=dict(pulses_ns=dma))))
            runs.append(dict(case=arm, job_dat=[s * 320 / 1e6 for s in sizes]))
        capture = dict(mode="image_c", timing_usable=True, trace_usable=True, cases=cases)
        score = dict(release_points_sectors=[194, 387, 508, 581], runs=runs)
        profiles = matched_profiles(capture, score)
        self.assertEqual(len(profiles["d4_2"]), 12)
        self.assertEqual(profiles["d4_2"][4][0], Job(194 * 320 + 320, 320))
        self.assertEqual(pool_profile(profiles, ("s3_0", "s3_7"))[0][-1],
                         Job(69 * 320 + 320, 320))
        cases[0]["trace"]["jobs"][1]["dma_ns"] += 320
        with self.assertRaisesRegex(ValueError, "raw edge accounting"):
            matched_profiles(capture, score)

    def test_half_open_pages_and_memory_budget(self):
        self.assertEqual(page_splits(PAGE - 8, 8), 0)
        self.assertEqual(page_splits(PAGE - 8, 10), 1)
        self.assertEqual(page_splits(PAGE - 8, PAGE + 10), 2)
        low = region_map("full_usb")
        high = region_map("bounded_usb")
        self.assertEqual((low["pins"], high["pins"]), (120, 144))
        self.assertEqual(high["rdram_free"], 45824)
        self.assertEqual(low["regions"]["stage1"][1], low["regions"]["usb"][0])
        self.assertLessEqual(high["regions"]["cart_upper"][1], high["regions"]["save_shadow"][0])

    def test_split_prices_observed_head_and_preserves_router_cut(self):
        ranked = [(layer, e) for layer in range(LAYERS) for e in range(4, EXPERTS)]
        cart = cart_offsets(ranked, "bounded_usb")
        routes = [[0, 1, 2, 3] for _ in range(LAYERS)]
        routes[0][0] = 21
        groups = [["sd"] * 4 for _ in routes]
        groups[0][0] = "cart"
        tasks, _ = decode_tasks(128, 8, groups, "concurrent")
        addressed, counts, _ = priced_tasks(tasks, routes, 31, cart, "bounded_usb")
        self.assertGreater(counts["head"], 0)
        self.assertGreater(counts["body"], 0)
        self.assertGreater(counts["cold"], 0)
        def profile(cuts):
            return (tuple(Job(s * 21000, 2300) for s in cuts),) * 12

        replay = Replay(profile(CONTROL), profile(SELECTED))
        plan, metrics, refills = project(addressed, True, replay)
        self.assertEqual(replay_sections(tuple(router_sections(addressed)), True, replay),
                         plan.makespan_ticks)
        self.assertEqual([r["sectors"] for r in refills[:4]],
                         [CONTROL, CONTROL, SELECTED, CONTROL])
        self.assertEqual([r["slot"] for r in refills[:4]], [0, 1, 0, 1])
        self.assertGreater(metrics["failed_polls"], 0)
        for reader in metrics["releases"].values():
            self.assertLess(reader["raw"], reader["head_start"])
            self.assertLessEqual(reader["head"], reader["pi"])


if __name__ == "__main__":
    unittest.main()

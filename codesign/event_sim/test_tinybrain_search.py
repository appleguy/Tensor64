import unittest

from .tinybrain_search import (CAPS, CONTROL, HIGH, LOW_PINS, PIN_BASE, STAGE,
                               Choice, candidates, critical, placement, project, timeline)
from .tinybrain_tick import EXPERT_BYTES, LAYERS, MIB, SD_BYTES, decode_tasks


class ThinkSearchTest(unittest.TestCase):
    def test_split_residency_and_fold(self):
        def case(key):
            return dict(id=key, prompt_tokens=1, generated_tokens=1,
                        routes=[[[key, key+1, key+2, key+3]] * LAYERS])
        layout = placement([case(0), case(4)], "bounded_usb", 0)
        self.assertEqual(CAPS, dict(reference=148, full_usb=120, bounded_usb=144))
        self.assertEqual(layout["rdram"][0], (0, 4))
        self.assertEqual(PIN_BASE + LOW_PINS * EXPERT_BYTES, STAGE)
        self.assertEqual(STAGE + 2 * SD_BYTES, 56 * MIB)
        self.assertEqual(layout["cart"][LOW_PINS]["offset"], HIGH)
        self.assertLessEqual(layout["cart"][-1]["offset"] + EXPERT_BYTES, 64 * MIB - 131072)

    def test_late_cuts_preserve_pi_and_trace_edges(self):
        groups = [("cart", "sd", "rdram", "sd")] + [("cart",) * 4] * (LAYERS - 1)
        tasks, _ = decode_tasks(128, 8, groups, "concurrent")
        winner = Choice((194, 193, 121, 73))
        self.assertIn(winner, list(candidates()))
        prices = dict(rate=24, command_us=200, gap_us=2)
        plan, _, manifest = project(tasks, winner, prices)
        self.assertEqual([b["sectors"] for b in manifest], [CONTROL, winner.sectors])
        self.assertEqual(sum(critical(plan).values()), plan.makespan_ticks)
        events = timeline(plan, manifest, prices)["traceEvents"]
        names = {e["name"] for e in events if e["ph"] == "X"}
        self.assertEqual(names, {s.name for s in plan.spans})
        for span in plan.spans:
            self.assertTrue(names.issuperset(span.dependencies))

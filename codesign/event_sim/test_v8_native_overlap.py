"""Boundary, resource and cost checks using small synthetic records."""
from dataclasses import replace
import unittest

from . import v8_native_overlap as o
from .v8_sd_profile import Callback


BAND = o.Band("prefill", "q", 2, -1, 0, 3, 51*3*12, 0)


class Lookahead(unittest.TestCase):
    def test_geometry_and_visibility(self):
        q = BAND
        self.assertEqual(o.edge(q, replace(q, number=1, retained=512)), "within")
        with self.assertRaises(ValueError):
            o.edge(q, replace(q, number=2))
        k = replace(q, item="k")
        self.assertEqual(o.edge(q, k), "between")
        self.assertIsNone(o.edge(q, replace(k, layer=3)))
        self.assertIsNone(o.edge(q, replace(k, phase="decode1")))
        self.assertIsNone(o.edge(replace(q, item="o"), replace(q, item="gate", expert=0)))
        with self.assertRaises(ValueError):
            o.edge(q, replace(k, retained=512))

    def test_next_selected_expert_only(self):
        d = replace(BAND, item="down", expert=5)
        self.assertEqual(o.edge(d, replace(d, item="gate", expert=11)), "routed")
        self.assertIsNone(o.edge(d, replace(d, item="gate", expert=4)))
        self.assertIsNone(o.edge(d, replace(d, item="up", expert=11)))
        self.assertIsNone(o.edge(None, d))
        self.assertIsNone(o.edge(d, None))

    def test_no_bounce_singleton_partial_or_intervening_read(self):
        cb = Callback(9, 2, "prefill", "q", "direct", 42, 2, 42*512, 1024)
        work = {1: BAND, 2: replace(BAND, number=1, retained=512)}
        clocks = {2: [dict(charges=dict(fast=dict(sd_wait=t))) for t in (1400, 400)]}
        self.assertEqual(len(list(o.transitions([cb], work, clocks))), 1)
        for rows in ([cb._replace(kind="bounce")], [cb, cb._replace(kind="partial")],
                     [cb._replace(sectors=1)], [cb._replace(file_call=3)]):
            self.assertFalse(list(o.transitions(rows, work, clocks)))
        self.assertFalse(list(o.transitions([cb], {0: BAND, 2: work[2]}, clocks)))
        with self.assertRaises(ValueError):
            list(o.transitions([cb._replace(used=1)], work, clocks))

    def test_min_before_mean_and_payment(self):
        cut = dict(idx=1, issue_slots=200, sectors=2, sd_wait=[160, 40])
        result = o.savings([cut])
        self.assertEqual(result["net_count"], [100, 40])
        self.assertEqual(result["covered_by_order"], [0, 1])
        self.assertEqual(result["min_slack_count_and_index"], [(-60, 1), (60, 1)])
        self.assertEqual(o.savings([cut], speed=2, reserve=20, fee=25)["net_count"], [25, -5])
        self.assertEqual(o.savings([cut], reserve=200, fee=1)["net_count"], [-1, -1])
        self.assertEqual(o.savings([])["net_count"], [0, 0])

    def test_exact_job_pairs_and_tail(self):
        self.assertEqual(o.paired_slots(BAND), (68+51)*12)
        self.assertEqual(o.paired_slots(replace(BAND, item="v")), BAND.slots)
        self.assertEqual(o.paired_slots(replace(BAND, jobs=1)), BAND.slots)
        with self.assertRaises(ValueError):
            o.paired_slots(replace(BAND, slots=BAND.slots-1))


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.342

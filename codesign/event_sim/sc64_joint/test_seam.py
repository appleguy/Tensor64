"""Synthetic observation order and byte ownership for the mixed seam replay."""
import unittest

from .seam import decode, plan_for, validate_piece


class SeamTest(unittest.TestCase):
    def test_two_slot_plan(self):
        plan = plan_for("on")
        self.assertEqual([(r.size, r.need) for r in plan.reads],
                         [(28416, 1), (256, 1), (28160, 1), (28416, 2), (28416, 2)])
        self.assertEqual(plan.reads[1].cart % 131072, 131072 - 256)
        self.assertEqual(plan.reads[2].cart % 131072, 0)
        self.assertEqual(plan.writes[0].lba + 111, plan.writes[1].lba)
        self.assertEqual(plan_for("on_poll").pause, 0)

    def test_no_consumer_access_beyond_head(self):
        spec = plan_for("skew").reads[3]
        attempt = dict(attempt=1, retired=2, idle=1000)
        row = dict(piece=3, attempt=1, cart=spec.cart, size=spec.size, seen=2,
                   wait=100, start=400, first=500, end=800, floor=1, before_ack=56832, ack=85248)

        def read(**values):
            return validate_piece(spec, {**row, **values}, 3, attempt, 400, 56832, 100)

        self.assertEqual(read(), 85248)
        for changed in (dict(wait=99), dict(start=399), dict(floor=0), dict(attempt=0),
                        dict(seen=1), dict(ack=85247), dict(before_ack=0), dict(end=1100)):
            with self.assertRaises(ValueError):
                read(**changed)
        attempt["retired"] = 1
        with self.assertRaises(ValueError):
            read()

    def test_requires_complete_run(self):
        for text in ("", "SEAM_OK\n%Error", "SEAM_OK\nSEAM_OK", "SEAM_OK\nMODEL fifo overflow"):
            with self.assertRaises(ValueError):
                decode("on", text)

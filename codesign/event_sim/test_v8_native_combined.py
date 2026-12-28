import unittest

from .v8_native_buffers import Call, simulate
from .v8_native_combined import Transfer, schedule


def calls(count, *, wait=80, slots=80):
    return [Call(i, i*128, 128, 64, slots, "within", ((4, wait, 10, 8),))
            for i in range(count)]


class CombinedCalendarTest(unittest.TestCase):
    def test_blank_residency_matches_two_slot_scopes(self):
        work = calls(5)
        for options in ({}, dict(check=32, poll=3, reserve=7)):
            base = simulate(work, 0, 2, **options)
            combined = schedule(work, {}, 0, **options)
            for field in ("saved", "exposed_wait", "polls", "max_live"):
                self.assertEqual(base[field], combined[field])

    def test_resident_work_advances_the_pending_successor(self):
        combined = schedule(calls(2), {0: Transfer(True)}, 0)
        self.assertEqual(combined["issued"], 1)
        self.assertEqual(combined["deleted_wait"], 80)
        self.assertEqual(combined["hits_with_pending"], 1)
        self.assertEqual(combined["exposed_wait"], 26)
        self.assertEqual(combined["io"], 54)

    def test_all_resident_retain_nonwait_work_and_seam(self):
        combined = schedule(calls(2), {0: Transfer(True, 1), 1: Transfer(True)}, 0, seam=5)
        self.assertEqual(combined["issued"], 0)
        self.assertEqual(combined["deleted_wait"], 160)
        self.assertEqual(combined["io"], 33)
        self.assertEqual(combined["saved"], 155)

    def test_resident_with_pending_does_not_take_a_third_page(self):
        combined = schedule(calls(7), {1: Transfer(True), 4: Transfer(True)}, 0,
                            check=32, poll=3, reserve=7)
        self.assertEqual(combined["issued"], 5)
        self.assertLessEqual(combined["max_live"], 2)
        self.assertGreater(combined["hits_with_pending"], 0)

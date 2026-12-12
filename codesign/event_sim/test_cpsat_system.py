"""Concrete scheduling counterexamples for the aggregate input adapter."""
from dataclasses import replace
from itertools import product
import unittest
from importlib.util import find_spec

from .cpsat_system import (ModelDescription, ModelError, build_tasks_and_leases,
                           frontier, solve_description)


def sample(**opts):
    m = ModelDescription("fixture", 1, 4, 2, 1025, 2, [
        {"name": "fast", "resources": ["rsp"], "ticks": 7},
        {"name": "slow", "resources": ["cpu"], "ticks": 13}],
        fixed_bytes=127, load_ticks={"fixture": 5})
    return replace(m, **opts)


class DescriptionTests(unittest.TestCase):
    def test_leases_in_bytes_until_final_consumer(self):
        tasks, leases = build_tasks_and_leases(sample(ring_slots=1), "fixture")
        self.assertEqual([(l.release, l.bytes) for l in leases], [("t0_pass1", 1025), ("t0_pass3", 1025)])
        self.assertEqual(tasks[1].depends_on, ("t0_load0", "t0_pass1"))

    def test_input_errors(self):
        for config in (sample(load_bytes=0), sample(passes=False), sample(ring_slots=-1),
                       sample(loads_per_token=9), sample(kernels=[]), sample(load_ticks={"other": 1})):
            with self.assertRaises(ModelError):
                build_tasks_and_leases(config, "fixture")


@unittest.skipUnless(find_spec("ortools"), "optional OR-Tools")
class ScheduleTests(unittest.TestCase):
    def solve(self, model, budget):
        return solve_description(model, regime="fixture", memory_limit=budget, workers=1)

    def test_one_byte_over_slot_and_serial_recurrence(self):
        self.assertFalse(self.solve(sample(), 1151))
        for budget, ticks, slots in ((1152, 38, 1), (2176, 38, 1), (2177, 33, 2)):
            r, = self.solve(sample(), budget)
            self.assertTrue(r["optimal"])
            self.assertEqual((r["makespan_ticks"], r["ring_slots"]), (ticks, slots))
            self.assertLessEqual(r["reserved_bytes"], budget)
        rows = frontier(sample(), regime="fixture", memory_steps=[1, 2, 3], workers=1)
        self.assertTrue(rows[0]["no_solution"])
        self.assertEqual([r["ring_slots"] for r in rows[1:]], [1, 2])

    def test_messages_cost_real_time(self):
        r, = self.solve(sample(loops=2, sd_ticks=11, isr_ticks=3), 2177)
        self.assertEqual(r["makespan_ticks"], (33 + 14) * 2)
        self.assertEqual(r["busy_ticks"]["pi"], 42)
        self.assertEqual(r["busy_ticks"]["sd"], 22)
        self.assertGreaterEqual(r["spans"]["t1_sd"]["start"], r["spans"]["t0_pass3"]["end"])

    def test_all_loads_have_consumers_and_no_early_recycle(self):
        for n, p in product(range(1, 6), repeat=2):
            m = sample(loads_per_token=n, passes=p, ring_slots=5)
            _, leases = build_tasks_and_leases(m, "fixture")
            r, = self.solve(m, 5252)
            for lease in leases:
                self.assertLessEqual(r["spans"][lease.issue]["end"], r["spans"][lease.release]["start"])
            self.assertLessEqual(r["reserved_bytes"], 5252)
        self.assertFalse(self.solve(sample(loads_per_token=5, passes=2, ring_slots=2), 1000000))

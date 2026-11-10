"""Choice scheduler checks; all durations are synthetic, not console evidence."""
import unittest
from .cpsat_schedule import (BufferLease, ChoiceTask, ResourceChoice as C,
                             solve_resource_choices)

class ChoiceTests(unittest.TestCase):
    def test_overlap_and_rank_distinct_assignments(self):
        tasks = [ChoiceTask('dma', (C('normal', 8, ('pi',)), C('fast', 4, ('pi',)))),
                 ChoiceTask('independent', (C('cpu', 6, ('cpu',)),)),
                 ChoiceTask('compute', (C('rsp', 5, ('rsp',)),), ('dma',))]
        got = solve_resource_choices(tasks, memory_limit=100, top=3)
        self.assertEqual([r['makespan_ticks'] for r in got], [9, 13])
        self.assertEqual(got[0]['spans']['dma']['choice'], 'fast')
        self.assertEqual(got[0]['spans']['independent']['start'], 0)
        self.assertTrue(all(r['optimal'] for r in got))

    def test_live_buffers_cover_use_and_limit_overlap(self):
        tasks = [ChoiceTask('a', (C('x', 2, ('pi',)),)),
                 ChoiceTask('b', (C('x', 2, ('pi',)),)),
                 ChoiceTask('use_a', (C('x', 5, ('rsp',)),), ('a',)),
                 ChoiceTask('use_b', (C('x', 5, ('rsp',)),), ('b',))]
        leases = [BufferLease('a', 'use_a', 10), BufferLease('b', 'use_b', 10)]
        tight = solve_resource_choices(tasks, leases, memory_limit=10, top=1)[0]
        loose = solve_resource_choices(tasks, leases, memory_limit=20, top=1)[0]
        self.assertEqual(tight['makespan_ticks'], 14)
        self.assertEqual(loose['makespan_ticks'], 12)
        self.assertEqual(solve_resource_choices(tasks, leases, memory_limit=9, top=1), [])

    def test_sp_and_pi_can_overlap_but_same_resource_cannot(self):
        tasks = [ChoiceTask('pi', (C('x', 5, ('pi',)),)),
                 ChoiceTask('sp', (C('x', 5, ('sp',)),)),
                 ChoiceTask('sp2', (C('x', 5, ('sp',)),))]
        sol = solve_resource_choices(tasks, memory_limit=0, top=1)[0]
        self.assertEqual(sol['makespan_ticks'], 10)
        self.assertEqual(sol['busy_ticks'], {'pi': 5, 'sp': 10})

if __name__ == '__main__': unittest.main()

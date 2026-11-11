"""Scheduling/ownership tests with diagnostic fixture prices, not N64 timing."""
import unittest
from dataclasses import replace

from .cpsat import Candidate, compare_candidates, replay_solution, solve
from .cpsat_interrupt import solve_interrupts
from .event_ir import Event, Graph, Lease
from .inventory import Quantity
from .placement import Buffer, reserved_bytes, verify_joint_placement
from .spec import UnpricedService
from .verify_schedule import Interval


def price(ticks):
    return Quantity(ticks, 'cp0_tick', 'DIAGNOSTIC-ASSUMPTION', 'test fixture')


def candidate(name, size, ticks, *, capacity=64):
    graph = Graph((Event('begin', 'fence', (), (), 'test'),
                   Event('work', 'work', ('begin',), ('cpu',), 'test', 'work'),
                   Event('end', 'fence', ('work',), (), 'test')), complete=True)
    return Candidate(name, graph, {'work': price(ticks)},
                     (Buffer('weights', size, 4, 'begin', 'end'),), capacity, 'same tensor work')


class RingCPSATTest(unittest.TestCase):
    def test_frontier_uses_bytes_and_time_with_same_model_baseline(self):
        rows = compare_candidates((candidate('base', 16, 10), candidate('smaller', 8, 10),
                                   candidate('tiny', 4, 14), candidate('large', 32, 8),
                                   candidate('dominated', 16, 15)), baseline_name='base', ticks_per_ms=1)
        by_name = {r['name']: r for r in rows}
        self.assertEqual({r['name'] for r in rows if r['pareto']}, {'smaller', 'tiny', 'large'})
        self.assertIsNone(by_name['base']['ms_per_MiB_freed'])
        self.assertIsNone(by_name['large']['ms_per_MiB_freed'])
        self.assertEqual(by_name['smaller']['ms_per_MiB_freed'], 0)
        self.assertAlmostEqual(by_name['tiny']['ms_per_MiB_freed'], 4 * (1 << 20) / 12)
        self.assertTrue(all(r['evidence'] == 'SIM-UNVALIDATED' for r in rows))
        self.assertTrue(all(r['cpsat_optimal'] for r in rows))
        self.assertTrue(all(r['candidate_family_solved'] for r in rows))
        self.assertEqual(by_name['tiny']['tick_utilization'], {'cpu': 1.0})

    def test_budget_infeasibility_and_work_contract(self):
        base = candidate('base', 16, 10)
        bad = candidate('too-big', 32, 10, capacity=16)
        row = compare_candidates((base, bad), baseline_name='base')[1]
        self.assertEqual(row['status'], 'INFEASIBLE')
        self.assertFalse(row['pareto'])
        self.assertIsNone(row['delta_ms'])
        self.assertNotIn('tick_ms', row)
        with self.assertRaisesRegex(ValueError, 'work-equivalence'):
            compare_candidates((base, replace(bad, work_id='different tensor work')), baseline_name='base')
        with self.assertRaisesRegex(ValueError, 'baseline'):
            compare_candidates((base,), baseline_name='absent')
        with self.assertRaises(UnpricedService):
            compare_candidates((replace(base, event_prices={}),), baseline_name='base')

    def test_reservations_count_generations_once_and_keep_spaces_separate(self):
        buffers = (Buffer('ring@0', 9, 8, 'a0', 'r0', storage='ring'),
                   Buffer('ring@1', 9, 8, 'a1', 'r1', storage='ring'),
                   Buffer('scratch', 7, 8, 'a0', 'r1'))
        self.assertEqual(reserved_bytes(buffers), {'rdram': 24})
        self.assertEqual(reserved_bytes(buffers, memory_spaces={
            'ring@0': 'rdram', 'ring@1': 'rdram', 'scratch': 'dmem'}), {'rdram': 16, 'dmem': 8})
        with self.assertRaisesRegex(ValueError, 'geometry changes'):
            reserved_bytes((buffers[0], replace(buffers[1], size=10)))
        with self.assertRaisesRegex(ValueError, 'geometry changes'):
            reserved_bytes(buffers[:2], memory_spaces={'ring@0': 'rdram', 'ring@1': 'dmem'})

    def test_solver_order_replay_differs_from_native_tick(self):
        graph = Graph((Event('a_long', 'work', (), ('cpu',), 'test', 'a_long'),
                       Event('b_short', 'work', (), ('cpu',), 'test', 'b_short'),
                       Event('c_tail', 'transfer', ('b_short',), ('pi',), 'test', 'c_tail')), complete=True)
        item = Candidate('order', graph, {k: price(v) for k, v in
                         [('a_long', 10), ('b_short', 1), ('c_tail', 20)]}, (), 64, 'same work')
        row = compare_candidates((item,), baseline_name='order')[0]
        self.assertEqual(row['native_tick_makespan_ticks'], 31)
        self.assertEqual(row['tick_makespan_ticks'], 21)
        self.assertEqual(row['cpsat_makespan_ticks'], 21)
        self.assertEqual(row['tick_busy_ticks'], {'cpu': 11, 'pi': 20})
        self.assertTrue(row['native_tick_placement_valid'])

    def test_solver_replay_preserves_closed_alias_gap(self):
        graph = Graph((Event('a', 'work', (), ('cpu',), 'test', 'a'),
                       Event('b', 'work', (), ('pi',), 'test', 'b')), complete=True)
        prices = {k: price(3) for k in ('a', 'b')}
        buffers = (Buffer('a', 8, 8, 'a', 'a'), Buffer('b', 8, 8, 'b', 'b'))
        item = Candidate('aliases', graph, prices, buffers, 8, 'same work')
        row = compare_candidates((item,), baseline_name='aliases')[0]
        self.assertEqual(row['tick_makespan_ticks'], 7)
        self.assertEqual(row['native_tick_makespan_ticks'], 3)
        self.assertFalse(row['native_tick_placement_valid'])
        self.assertIn('timed live address alias', row['native_tick_placement_error'])
        self.assertEqual(row['placement_extent_bytes'], {'rdram': 8})
        self.assertEqual(row['rdram_reserved_bytes'], 16)  # static allocation ledger, not dynamic peak
        result = solve(graph, {}, buffers=buffers, capacity=8, event_prices=prices)
        spans = replay_solution(graph, prices, result, buffers=buffers, capacity=8)
        self.assertEqual({s.event_id for s in spans}, {'a', 'b'})
        witness = {s.event_id: Interval(s.start, s.end) for s in spans}
        self.assertEqual(verify_joint_placement(graph, {}, witness, buffers, 8,
                                               result.placement, event_prices=prices), 7)

    def test_generation_edge_is_required_and_replayed(self):
        events = (Event('a0', 'transfer', (), ('pi',), 'test', 'a0'),
                  Event('r0', 'fence', ('a0',), (), 'test'),
                  Event('a1', 'transfer', ('r0',), ('pi',), 'test', 'a1'),
                  Event('r1', 'fence', ('a1',), (), 'test'))
        leases = (Lease('ring', 0, 'a0', 'r0'), Lease('ring', 1, 'a1', 'r1'))
        graph = Graph(events, leases, complete=True)
        buffers = (Buffer('ring@0', 8, 8, 'a0', 'r0', storage='ring'),
                   Buffer('ring@1', 8, 8, 'a1', 'r1', storage='ring'))
        item = Candidate('generations', graph, {'a0': price(1), 'a1': price(1)},
                         buffers, 8, 'same work')
        row = compare_candidates((item,), baseline_name='generations')[0]
        self.assertEqual(row['rdram_reserved_bytes'], 8)
        self.assertEqual(row['tick_makespan_ticks'], 3)
        with self.assertRaisesRegex(ValueError, 'region reused before prior release'):
            Graph(events[:2] + (replace(events[2], prerequisites=()), events[3]), leases, complete=True)

    def test_interrupt_event_prices_preserve_single_isr_domain(self):
        events = (Event('main', 'work', (), ('cpu',), 'test', 'same', interruptible_at=(1,)),
                  Event('pi', 'transfer', (), ('pi',), 'test', 'same'),
                  Event('irq', 'interrupt', ('pi',), ('cpu',), 'test', 'same',
                        kind='isr', triggered_by='pi', priority=1),
                  Event('next', 'work', ('pi',), ('rsp',), 'test', 'same'))
        graph = Graph(events, complete=True)
        prices = {k: price(v) for k, v in [('main', 100), ('pi', 30), ('irq', 20), ('next', 1)]}
        self.assertEqual(solve_interrupts(graph, {}, event_prices=prices).makespan, 120)
        with self.assertRaisesRegex(ValueError, 'not both'):
            solve_interrupts(graph, {'same': price(1)}, event_prices=prices)
        with self.assertRaises(UnpricedService):
            solve_interrupts(graph, {}, event_prices={'main': price(1)})
        with self.assertRaisesRegex(ValueError, 'single ISR'):
            solve_interrupts(Graph(events + (replace(events[2], id='irq2'),), complete=True), {},
                             event_prices=prices)

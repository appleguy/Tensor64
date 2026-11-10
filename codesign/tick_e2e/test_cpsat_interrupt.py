import unittest
from dataclasses import replace
from .cpsat_interrupt import solve_interrupts
from .event_ir import Event, Graph
from .inventory import Quantity
from .replay import replay


class InterruptSolverTest(unittest.TestCase):
    def setUp(self):
        self.events = (
            Event('main', 'work', (), ('cpu',), 'test', 'main', interruptible_at=(1,)),
            Event('pi', 'transfer', (), ('pi',), 'test', 'pi'),
            Event('irq', 'interrupt', ('pi',), ('cpu',), 'test', 'irq', kind='isr', triggered_by='pi', priority=1),
            Event('next', 'issue', ('pi',), ('rsp',), 'test', 'next'),
        )
        self.prices = {k: Quantity(v, 'cp0_tick', 'fixture', 'fixture') for k, v in [('main', 100), ('pi', 30), ('irq', 20), ('next', 1)]}

    def test_preemption(self):
        graph = Graph(self.events, complete=True)
        result = solve_interrupts(graph, self.prices)
        self.assertTrue(result.optimal)
        self.assertEqual(result.makespan, 120)
        self.assertEqual(result.objective_bound, 120)
        self.assertEqual(result.makespan, max(x.end for x in replay(graph, self.prices)))
        self.assertEqual([(x.start, x.end) for x in result.witness['main']], [(0,30), (50,120)])

    def test_atomic_wait(self):
        events = (replace(self.events[0], interruptible_at=()),) + self.events[1:]
        graph = Graph(events, complete=True)
        result = solve_interrupts(graph, self.prices)
        self.assertEqual(result.makespan, max(x.end for x in replay(graph, self.prices)))
        irq = result.witness['irq'][0]
        pi = result.witness['pi'][0]
        self.assertEqual(bool(result.wait_reasons), irq.start > pi.end)
        if result.wait_reasons:
            self.assertEqual(result.wait_reasons['irq'], 'isr_blocked_by_atomic')

    def test_reject_multiple_isr(self):
        second = replace(self.events[2], id='irq2')
        with self.assertRaisesRegex(ValueError, 'single ISR'):
            solve_interrupts(Graph(self.events + (second,), complete=True), self.prices)

    def test_same_tick_interrupt_priority(self):
        events = (
            Event('pi', 'transfer', (), ('pi',), 'test', 'pi'),
            Event('first', 'work', (), ('cpu',), 'test', 'pi'),
            Event('second', 'work', ('first',), ('cpu',), 'test', 'next'),
            Event('irq', 'interrupt', ('pi',), ('cpu',), 'test', 'irq', kind='isr', triggered_by='pi', priority=1),
        )
        graph = Graph(events, complete=True)
        result = solve_interrupts(graph, self.prices)
        self.assertEqual(result.makespan, max(x.end for x in replay(graph, self.prices)))
        pi = result.witness['pi'][0]
        irq = result.witness['irq'][0]
        self.assertEqual(irq.start, pi.end)

    def test_time_limited_status_never_misreported(self):
        graph = Graph(self.events, complete=True)
        result = solve_interrupts(graph, self.prices, time_limit_seconds=1e-12)
        self.assertEqual(result.optimal, result.status == 'OPTIMAL')
        if result.witness is None:
            self.assertIsNone(result.makespan)

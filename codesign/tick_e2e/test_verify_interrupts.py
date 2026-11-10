import unittest
from dataclasses import replace
from .event_ir import Event, Graph
from .inventory import Quantity
from .verify_schedule import Interval
from .verify_interrupts import verify_interrupt_schedule


class InterruptVerifierTest(unittest.TestCase):
    def setUp(self):
        self.graph = Graph((
            Event('main', 'work', (), ('cpu',), 'test', 'main', interruptible_at=(1,)),
            Event('pi', 'transfer', (), ('pi',), 'test', 'pi'),
            Event('irq', 'interrupt', ('pi',), ('cpu',), 'test', 'irq', kind='isr', triggered_by='pi', priority=1),
            Event('next', 'issue', ('pi',), ('rsp',), 'test', 'next'),
        ), complete=True)
        self.prices = {k: Quantity(v, 'cp0_tick', 'test', 'fixture') for k, v in [('main', 100), ('pi', 30), ('irq', 20), ('next', 1)]}
        self.witness = {'main': (Interval(0,30), Interval(50,120)), 'pi': (Interval(0,30),),
                        'irq': (Interval(30,50),), 'next': (Interval(50,51),)}

    def test_valid(self):
        self.assertEqual(verify_interrupt_schedule(self.graph, self.prices, self.witness), 120)

    def test_fence(self):
        self.witness['next'] = (Interval(30,31),)
        with self.assertRaisesRegex(ValueError, 'dependency'):
            verify_interrupt_schedule(self.graph, self.prices, self.witness)

    def test_delayed_interrupt_rejected(self):
        self.witness['main'] = (Interval(0,31), Interval(51,120))
        self.witness['irq'] = (Interval(31,51),)
        self.witness['next'] = (Interval(51,52),)
        with self.assertRaisesRegex(ValueError, 'priority'):
            verify_interrupt_schedule(self.graph, self.prices, self.witness)

    def test_atomic_wait(self):
        events = list(self.graph.events)
        events[0] = replace(events[0], interruptible_at=())
        graph = Graph(tuple(events), complete=True)
        self.witness['main'] = (Interval(0,100),)
        self.witness['irq'] = (Interval(100,120),)
        self.witness['next'] = (Interval(120,121),)
        self.assertEqual(verify_interrupt_schedule(graph, self.prices, self.witness), 121)

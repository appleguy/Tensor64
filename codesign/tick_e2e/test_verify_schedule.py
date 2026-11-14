import unittest

from codesign.tick_e2e.event_ir import Event, Graph
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.spec import UnpricedService
from codesign.tick_e2e.verify_schedule import Interval, verify_schedule


class VerifyScheduleTest(unittest.TestCase):
    def setUp(self):
        self.graph = Graph((Event('cpu', 'work', (), ('CPU',), 'fixture', 'cpu'),
                            Event('pi', 'transfer', (), ('PI',), 'fixture', 'pi'),
                            Event('isr', 'interrupt', ('pi',), ('CPU',), 'fixture', 'isr')), complete=True)
        self.prices = {k: Quantity(v, 'cp0_tick', 'fixture', 'fixture')
                       for k, v in [('cpu', 3), ('pi', 2), ('isr', 1)]}
        self.witness = {'cpu': Interval(0, 3), 'pi': Interval(0, 2), 'isr': Interval(3, 4)}

    def test_valid_and_unpriced(self):
        self.assertEqual(verify_schedule(self.graph, self.prices, self.witness), 4)
        with self.assertRaises(UnpricedService):
            verify_schedule(self.graph, {}, self.witness)

    def test_overlap_and_dependency(self):
        self.witness['isr'] = Interval(2, 3)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            verify_schedule(self.graph, self.prices, self.witness)
        self.witness['isr'] = Interval(1, 2)
        with self.assertRaisesRegex(ValueError, 'dependency'):
            verify_schedule(self.graph, self.prices, self.witness)

    def test_missing_and_bad_duration(self):
        self.witness.pop('pi')
        with self.assertRaisesRegex(ValueError, 'event set'):
            verify_schedule(self.graph, self.prices, self.witness)
        self.witness['pi'] = Interval(0, 1)
        with self.assertRaisesRegex(ValueError, 'duration'):
            verify_schedule(self.graph, self.prices, self.witness)

    def test_rejects_unresolved_choices_and_interrupt_priority(self):
        alternative = Graph((Event('a', 'work', (), ('CPU',), 'fixture', 'cpu',
                                   alt_group='path', alt_choice='a'),), complete=True)
        with self.assertRaisesRegex(ValueError, 'fixed alternative'):
            verify_schedule(alternative, self.prices, {'a': Interval(0, 3)})
        interrupt = Graph((Event('trigger', 'work', (), (), 'fixture'),
                           Event('handler', 'interrupt', ('trigger',), ('cpu',),
                                 'fixture', 'isr', kind='isr',
                                 triggered_by='trigger', priority=1)), complete=True)
        with self.assertRaisesRegex(ValueError, 'interrupt verifier'):
            verify_schedule(interrupt, self.prices,
                            {'trigger': Interval(0, 0), 'handler': Interval(0, 1)})

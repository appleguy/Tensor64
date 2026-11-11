import unittest
from .event_ir import Event, Graph
from .token_triage import diagnose
from .g3_recipe import compile_g3_reference


class TokenTriageTest(unittest.TestCase):
    def test_default_reference_diagnostic(self):
        report = diagnose(compile_g3_reference())
        self.assertFalse(report['graph_complete'])
        self.assertGreater(report['priced_events'], 0)
        self.assertGreater(report['unpriced_events'], 0)
        self.assertEqual(report['priced_events'], sum(x['priced'] for x in report['groups'].values()))
        self.assertEqual(report['unpriced_events'], sum(x['unpriced'] for x in report['groups'].values()))
        self.assertIsNone(report['conditional_serial_upper_ms'])
        self.assertAlmostEqual(777.092261, report['reference_ms'])

    def test_unpriced_and_conditional_bound(self):
        event = Event('op', 'unknown', (), ('cpu',), 'source', 'service')
        graph = Graph((event,), (), False, ('missing guest work',))
        report = diagnose(graph)
        self.assertFalse(report['graph_complete'])
        self.assertEqual(1, report['unpriced_events'])
        self.assertEqual({'priced': 0, 'unpriced': 1}, report['groups']['unknown'])
        self.assertEqual(0, report['priced_only_replay_ms'])
        self.assertIsNone(report['conditional_serial_upper_ms'])
        report = diagnose(graph, {'unknown': {'ticks': 46875, 'source': 'scenario'}})
        self.assertEqual(1, report['conditional_serial_upper_ms'])
        self.assertIn('not a full-token bound', report['upper_warning'])
        with self.assertRaises(ValueError):
            diagnose(graph, {'unknown': {'ticks': 1}})
        with self.assertRaises(ValueError):
            diagnose(graph, {'unknown': {'ticks': True, 'source': 'bad'}})


if __name__ == '__main__':
    unittest.main()

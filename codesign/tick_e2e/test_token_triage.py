import unittest
import json
from io import StringIO
from pathlib import Path
from unittest.mock import patch
from .event_ir import Event, Graph
from .token_triage import diagnose, main
from .g3_recipe import compile_g3_reference


class TokenTriageTest(unittest.TestCase):
    def test_default_reference_diagnostic(self):
        report = diagnose(compile_g3_reference())
        self.assertFalse(report['graph_complete'])
        self.assertGreater(report['priced_events'], 0)
        self.assertGreater(report['unpriced_events'], 0)
        self.assertEqual(report['events'], report['priced_events'] + report['unpriced_events'] + report['zero_service_events'])
        self.assertEqual(report['priced_events'], sum(x['priced'] for x in report['groups'].values()))
        self.assertEqual(report['unpriced_events'], sum(x['unpriced'] for x in report['groups'].values()))
        self.assertIsNone(report['conditional_serial_upper_ms'])
        self.assertAlmostEqual(777.092261, report['reference_ms'])

    def test_conditional_numerics_scope(self):
        from .service_catalog import price_graph, G3_PI_SOURCE, TILE_SOURCE
        events = (
            Event('p00.norm_q', 'norm_quant', (), ('cpu',), G3_PI_SOURCE, 'a'),
            Event('p00.o_quant', 'activation_quant', (), ('cpu',), G3_PI_SOURCE, 'b'),
            Event('p00.shared_down_quant', 'activation_quant', (), ('cpu',), G3_PI_SOURCE, 'c'),
            Event('p00.wg.tile0.counter', 'tile_counter_publish', (), ('rsp',), TILE_SOURCE, 'd'),
        )
        graph = Graph(events, (), False, ('partial',))
        self.assertEqual(0, len(price_graph(graph).prices))
        pricing = price_graph(graph, numerics_profile='synthetic-warm')
        self.assertEqual({'p00.norm_q', 'p00.o_quant', 'p00.wg.tile0.counter'}, set(pricing.prices))
        self.assertEqual('p00.shared_down_quant', pricing.unpriced[0]['event_id'])

    def test_conditional_dma_profiles(self):
        from .service_catalog import price_graph, SCALED_GROUP_SOURCE, SP_ATTENTION_SOURCE
        from .inventory import Quantity
        q = lambda n: Quantity(n, 'byte', 'SOURCE-CODE', 'test')
        graph = Graph((Event('a', 'sp_input_dma_weight', (), ('sp_dma',), SCALED_GROUP_SOURCE, 'a', q(1024)),
                       Event('b', 'sp_output_dma', (), ('sp_dma',), SP_ATTENTION_SOURCE, 'b', q(512)),
                       Event('p00.q.sp.chunk0.scales', 'sp_input_dma_scales_2d', (), ('sp_dma',), SCALED_GROUP_SOURCE, 'd', q(64)),
                       Event('p00.wg.sp.chunk0.scales', 'sp_input_dma_scales_2d', (), ('sp_dma',), SCALED_GROUP_SOURCE, 'f', q(64)),
                       Event('p00.wd.sp.chunk0.scales', 'sp_input_dma_scales_2d', (), ('sp_dma',), SCALED_GROUP_SOURCE, 'e', q(88))), (), False, ('partial',))
        lower = price_graph(graph, dma_profile='pi_idle_lower')
        upper = price_graph(graph, dma_profile='pi_idle_upper')
        self.assertEqual({'a', 'b', 'p00.q.sp.chunk0.scales', 'p00.wg.sp.chunk0.scales',
                          'p00.wd.sp.chunk0.scales'}, set(lower.prices))
        self.assertEqual(set(), {x['event_id'] for x in lower.unpriced})
        self.assertGreater(upper.prices['a'].value, lower.prices['a'].value)
        self.assertGreater(upper.prices['b'].value, lower.prices['b'].value)
        # 64-byte 8x8 pitch-256 row: 45 busy-lower ticks, 119 issue-to-idle-upper.
        self.assertEqual(45, lower.prices['p00.q.sp.chunk0.scales'].value)
        self.assertEqual(119, upper.prices['p00.q.sp.chunk0.scales'].value)
        self.assertEqual(lower.prices['p00.q.sp.chunk0.scales'], lower.prices['p00.wg.sp.chunk0.scales'])
        self.assertIn('INTERPOLATED', repr(lower.prices['p00.wd.sp.chunk0.scales']))
        self.assertGreater(lower.prices['p00.wd.sp.chunk0.scales'].value,
                           lower.prices['p00.q.sp.chunk0.scales'].value)
        with self.assertRaisesRegex(ValueError, 'unpriced sp_dma'):
            price_graph(Graph((Event('p00.wd.sp.chunk0.scales', 'sp_input_dma_scales_2d', (), ('sp_dma',),
                                      SCALED_GROUP_SOURCE, 'c', q(256)),),
                              (), False, ('partial',)), dma_profile='pi_idle_lower')

    def test_command_expands_and_reports_gap(self):
        graph = Graph((Event('op', 'unknown', (), ('cpu',), 'source', 'service'),),
                      (), False, ('missing',))
        out = StringIO()
        with patch('sys.argv', ['token_triage', '--expanded', '--overlap']), \
             patch('sys.stdout', out), \
             patch(f'{__package__}.token_triage.compile_g3_reference', return_value=graph), \
             patch(f'{__package__}.full_expansion.expand_all', return_value=graph) as expand:
            main()
        expand.assert_called_once_with(graph, overlap=True)
        report = json.loads(out.getvalue())
        self.assertEqual(-777.092261, report['priced_only_gap_to_reference_ms'])
        self.assertIsNone(report['conditional_serial_upper_ms'])
        with patch('sys.argv', ['token_triage', '--overlap']), patch('sys.stderr', StringIO()):
            with self.assertRaises(SystemExit):
                main()

    def test_strict_command_rejects_partial_graph(self):
        graph = Graph((Event('op', 'unknown', (), ('cpu',), 'source', 'service'),),
                      (), False, ('missing',))
        with patch('sys.argv', ['token_triage', '--require-bounds']), patch('sys.stdout', StringIO()), \
             patch(f'{__package__}.token_triage.compile_g3_reference', return_value=graph):
            with self.assertRaises(SystemExit) as result:
                main()
        self.assertEqual(2, result.exception.code)

    def test_unpriced_and_conditional_bound(self):
        event = Event('op', 'unknown', (), ('cpu',), 'source', 'service')
        graph = Graph((event,), (), False, ('missing guest work',))
        report = diagnose(graph)
        self.assertFalse(report['graph_complete'])
        self.assertEqual(1, report['unpriced_events'])
        self.assertEqual({'priced': 0, 'unpriced': 1}, report['groups']['unknown'])
        self.assertEqual([{'operation': 'unknown', 'source': 'source', 'resources': ['cpu'],
                           'priced': 0, 'unpriced': 1}], report['source_groups'])
        self.assertEqual(0, report['priced_only_replay_ms'])
        self.assertIsNone(report['conditional_serial_upper_ms'])
        report = diagnose(graph, {'unknown': {'ticks': 46875, 'source': 'scenario'}})
        self.assertEqual(1, report['conditional_serial_upper_ms'])
        self.assertAlmostEqual(1 - 777.092261, report['conditional_serial_upper_gap_ms'])
        self.assertIn('not a full-token bound', report['upper_warning'])
        with self.assertRaises(ValueError):
            diagnose(graph, {'unknown': {'ticks': 1}})
        with self.assertRaises(ValueError):
            diagnose(graph, {'unknown': {'ticks': True, 'source': 'bad'}})
        with self.assertRaisesRegex(ValueError, 'unknown operations'):
            diagnose(graph, {'typo': {'ticks': 1, 'source': 'scenario'}})

    def test_conservative_bounds_coverage(self):
        bounds_path = Path(__file__).parent / 'conservative_bounds.json'
        self.assertTrue(bounds_path.is_file())
        with bounds_path.open() as f:
            bounds = json.load(f)
        from .full_expansion import expand_all
        graph = expand_all(compile_g3_reference(), overlap=True)
        report = diagnose(graph, bounds)
        self.assertEqual([], report['missing_bound_operations'])
        self.assertIsNotNone(report['conditional_serial_upper_ms'])
        self.assertGreater(report['conditional_serial_upper_ms'], report['reference_ms'])
        self.assertGreater(report['conditional_serial_upper_gap_ms'], 0)

    def test_conservative_cli_flag(self):
        graph = Graph((Event('op', 'norm_quant', (), ('cpu',), 'source', 'service'),),
                      (), False, ('missing',))
        out = StringIO()
        with patch('sys.argv', ['token_triage', '--conservative']), \
             patch('sys.stdout', out), \
             patch(f'{__package__}.token_triage.compile_g3_reference', return_value=graph):
            main()
        report = json.loads(out.getvalue())
        self.assertIsNotNone(report['conditional_serial_upper_ms'])
        self.assertEqual('hot-traced', report['pricing_profiles']['cache_profile'])
        self.assertGreater(report['pricing_heldout_max_relative_error']['tile_epilogue'], 0)


if __name__ == '__main__':
    unittest.main()

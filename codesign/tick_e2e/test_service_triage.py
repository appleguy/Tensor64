import unittest
from collections import Counter

from codesign.tick_e2e.g3_recipe import compile_g3_reference
from codesign.tick_e2e.event_ir import IncompleteGraphError
from codesign.tick_e2e.replay import replay
from codesign.tick_e2e.service_catalog import price_graph
from codesign.tick_e2e.service_triage import group_services, unpriced_source_families


class ServiceTriageTest(unittest.TestCase):
    def test_partition_and_evidence(self):
        graph = compile_g3_reference()
        prices = price_graph(graph)
        groups = group_services(graph)
        ids = [event for group in groups for event in group['event_ids']]
        expected = [e.id for e in graph.events if e.service_ref is not None]
        self.assertEqual(Counter(ids), Counter(expected))
        missing = [g for g in groups if g['status'] == 'UNPRICED']
        self.assertEqual(sum(g['count'] for g in missing), len(prices.unpriced))
        self.assertEqual([g['count'] for g in missing], sorted((g['count'] for g in missing), reverse=True))
        self.assertTrue(all(g['estimated_total_ticks'] is None for g in missing))
        self.assertTrue(all(g['estimated_total_ticks'] > 0 for g in groups if g['status'] != 'UNPRICED'))
        self.assertTrue(all(g['reason'] and g['candidate'] for g in groups))
        self.assertTrue(all(g['probe_required'] == (g['status'] == 'UNPRICED') for g in groups))
        self.assertTrue(all(g['candidate_source'] and g['candidate_evidence_class']
                            for g in groups if g['status'] != 'UNPRICED'))
        self.assertTrue(all(g['evidence_class'] is None for g in missing))
        self.assertTrue(all(g['evidence_class'] for g in groups if g['status'] != 'UNPRICED'))
        dma = next(g for g in missing if g['operation'] == 'sp_output_dma')
        self.assertIn('not an exclusive DMA occupancy', dma['reason'])
        self.assertEqual(dma['candidate_evidence_class'], 'SIM-TICK-PHYS-CALIBRATED')
        self.assertEqual(dma['candidate_source'], 'codesign/event_sim/sp_dma_term.py')
        body = next(g for g in missing if g['operation'] == 'rsp_tile_compute')
        self.assertEqual(body['candidate_evidence_class'], 'ARES-BODY-ONLY')
        counter = next(g for g in missing if g['operation'] == 'tile_counter_publish')
        self.assertIsNone(counter['candidate_source'])
        self.assertIn('control or command work', counter['reason'])
        attention = next(g for g in missing if g['operation'] == 'rsp_command_opaque'
                         and 'attention_pipeline.h' in g['source'])
        self.assertIsNone(attention['candidate_evidence_class'])
        opaque_gemv = next(g for g in missing if g['operation'] == 'rsp_command_opaque'
                           and 'x5v6_main.c:rsp_gemv' in g['source'])
        self.assertEqual(opaque_gemv['candidate_evidence_class'], 'ARES-BODY-ONLY')
        self.assertIn('cannot price an opaque command', opaque_gemv['reason'])
        sampler = next(g for g in groups if g['operation'] == 'sampler')
        self.assertIn('real logits/history', sampler['price_uncertainty'])
        self.assertTrue(any(g['status'] == 'REUSED' and g['operation'] == 'pi_weight' for g in groups))
        self.assertTrue(any(g['status'] == 'REUSED' and g['operation'] == 'sampler' for g in groups))

    def test_unpriced_source_family_coverage(self):
        groups = group_services(compile_g3_reference())
        families = unpriced_source_families(groups)
        missing = [g for g in groups if g['status'] == 'UNPRICED']
        self.assertEqual(sum(f['event_count'] for f in families), sum(g['count'] for g in missing))
        self.assertEqual(sum(f['group_count'] for f in families), len(missing))
        self.assertEqual([f['event_count'] for f in families],
                         sorted((f['event_count'] for f in families), reverse=True))
        self.assertTrue(all(sum(o['count'] for o in f['operations']) == f['event_count'] for f in families))
        self.assertTrue(all(len(f['operations']) == 1 for f in families if f['simulation_operation']))
        self.assertTrue(all('estimated_total_ticks' not in f for f in families))

    def test_explicit_profiles_propagate_to_triage(self):
        graph = compile_g3_reference()
        groups = group_services(graph, cache_profile='cold-traced', tile_profile='synthetic-cold')
        prices = price_graph(graph, cache_profile='cold-traced', tile_profile='synthetic-cold')
        self.assertEqual(sum(g['count'] for g in groups if g['status'] == 'UNPRICED'), len(prices.unpriced))
        self.assertEqual(len(prices.unpriced), 6433)
        for op in ('tile_epilogue', 'cache_invalidate'):
            g = next(g for g in groups if g['operation'] == op and g['status'] == 'REUSED')
            self.assertIn('explicit profile=', g['reason'])
            self.assertIn('synthetic', g['price_uncertainty'])
        with self.assertRaises(ValueError):
            group_services(graph, tile_profile='invalid')

    def test_expanded_attention_explicit_missing_probes(self):
        from .sp_attention import expand_half
        graph = compile_g3_reference()
        graph = expand_half(graph, 'p00.attention.key0.half0')
        graph = expand_half(graph, 'p00.attention.value0.execute')
        missing = {x['event_id']: x for x in price_graph(graph).unpriced}
        expected = {
            'p00.attention.key0.half0.sp.vector_load': 'attention_ka_vector_load_probe',
            'p00.attention.value0.execute.sp.result_init': 'attention_ko_result_init_probe',
            'p00.attention.key0.half0.sp.output': 'attention_sp_output_occupancy_probe',
            'p00.attention.value0.execute.sp.output': 'attention_sp_output_occupancy_probe',
        }
        for event_id, probe in expected.items():
            self.assertEqual(missing[event_id]['missing_probe'], probe)
            self.assertTrue(missing[event_id]['detail'])
        groups = group_services(graph)
        for probe in set(expected.values()):
            self.assertTrue(any(g['candidate'] == probe and g['status'] == 'UNPRICED' for g in groups))

    def test_partial_graph_refuses_full_replay(self):
        graph = compile_g3_reference()
        with self.assertRaises(IncompleteGraphError):
            replay(graph, {}, event_prices=price_graph(graph).prices)


if __name__ == '__main__':
    unittest.main()

import unittest
from dataclasses import replace
from fractions import Fraction

from codesign.event_sim import g3_edges
from codesign.event_sim.test_g3_edges import fixture, resign
from codesign.tick_e2e.compiler import compile_token_graph
from codesign.tick_e2e.spec import Spec
from codesign.tick_e2e.test_compiler import supported
from codesign.tick_e2e.service_catalog import pi_v2_ticks, price_graph, join_edges, PI_SOURCE, SAMPLER_RECORD
from codesign.tick_e2e.fit_sampler import predict, leave_one_out_prediction
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.sp_gemv_overlap import expand


class CatalogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = compile_token_graph(Spec.from_dict(supported()))

    def test_scaled_group_profile_and_scope(self):
        graph = expand('kernel', 32, 128)
        event = next(e for e in graph.events if e.operation == 'rsp_scaled_i4_group')
        self.assertNotIn(event.id, price_graph(graph).prices)
        priced = price_graph(graph, scaled_group_profile='synthetic-resident')
        self.assertEqual(priced.prices[event.id].value, 608)
        self.assertIn('611.5', priced.prices[event.id].uncertainty)
        for changed in (replace(event, source='other'), replace(event, resources=('cpu',)),
                        replace(event, size=Quantity(1, 'byte', 'test', 'test'))):
            changed_graph = replace(graph, events=tuple(changed if e.id == event.id else e for e in graph.events))
            self.assertNotIn(event.id, price_graph(changed_graph, scaled_group_profile='synthetic-resident').prices)
        with self.assertRaisesRegex(ValueError, 'scaled group profile'):
            price_graph(graph, scaled_group_profile='unknown')

    def test_source_points(self):
        points = [(512,1286),(1024,2511),(2048,4990),(4096,9932),
                  (8192,19771),(16384,39510),(32768,78962),(65536,157854),
                  (131072,315685),(262144,631204),(1048576,2524786)]
        for size, measured in points:
            self.assertLessEqual(abs(pi_v2_ticks(size) - measured), 38)
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError): pi_v2_ticks(invalid)

    def test_partial_and_provenance(self):
        result = price_graph(self.graph)
        self.assertFalse(result.graph_complete)
        self.assertEqual(len(result.prices), 22)
        self.assertTrue(result.unpriced)
        sampler = result.prices['token.sample_t75']
        self.assertEqual(sampler.value, 299951)
        self.assertIn('guest-0.log', sampler.source)
        self.assertIn('guest-1.log', sampler.uncertainty)
        self.assertIn('synthetic', sampler.calibration_domain)
        self.assertEqual(result.prices['token.input_pi'].source, 'codesign/tick_e2e/g3_remaining_services_calibration.json')
        self.assertTrue(all(q.source == PI_SOURCE and q.unit == 'cp0_tick' for k, q in result.prices.items() if k not in ('token.sample_t75', 'token.input_pi')))
        self.assertTrue(all(x['reason'] == 'UNPRICED_SERVICE' for x in result.unpriced))
        with self.assertRaisesRegex(ValueError, 'contention'): price_graph(self.graph, contention='stress')

    def test_pi_reuse_requires_matching_source_and_measured_size_domain(self):
        e = next(e for e in self.graph.events if e.operation == 'pi_weight')
        def sized(n):
            return Quantity(n, 'byte', 'test', 'fixture')
        for changed in (replace(e, source='unknown'), replace(e, size=None),
                        replace(e, size=sized(0)), replace(e, size=sized(272)),
                        replace(e, size=sized(513)), replace(e, size=sized(1048592))):
            graph = replace(self.graph, events=tuple(changed if x.id == e.id else x for x in self.graph.events))
            result = price_graph(graph)
            self.assertNotIn(e.id, result.prices)
            self.assertTrue(any(item['event_id'] == e.id for item in result.unpriced))
        self.assertIn(e.id, price_graph(self.graph).prices)

    def test_sampler_refit_validation_scope(self):
        record = SAMPLER_RECORD
        self.assertEqual(set(record['nodes']), {'2048', '4096', '8192', '12288', '16384'})
        self.assertIn('no sizes held out', record['heldout_split'])
        self.assertEqual(len(record['heldout']), 15)
        self.assertTrue(all(x['capture'] != 'guest-0' or x['pattern'] == 1 for x in record['heldout']))
        self.assertLess(record['max_relative_error'], 0.03)
        self.assertEqual(len(record['leave_one_size_out']), 20)
        self.assertGreater(record['leave_one_size_out_max_relative_error']['2048'], .03)
        self.assertGreater(record['leave_one_size_out_max_relative_error']['4096'], .03)
        for n in ('8192', '12288', '16384'):
            self.assertLess(record['leave_one_size_out_max_relative_error'][n], .03)
        self.assertEqual(leave_one_out_prediction({1: Fraction(1), 2: Fraction(2), 3: Fraction(3)}, 1), 1)
        self.assertEqual(leave_one_out_prediction({1: Fraction(1), 2: Fraction(2), 3: Fraction(3)}, 2), 2)
        self.assertGreater(max(x['relative_error'] for x in record['prior_fit_heldout_sizes']
                               if x['vocab'] == 4096), 0.03)
        nodes = {2048: Fraction(10), 4096: Fraction(20)}
        self.assertEqual(predict(nodes, 3072), 15)
        with self.assertRaises(ValueError):
            predict(nodes, 4097)

    def test_cache_wrapper_pricing_requires_explicit_profile(self):
        base = price_graph(self.graph)
        self.assertNotIn('p00.wg.tile0.invalidate', base.prices)
        for profile, ticks in (('cold-traced', 143), ('hot-traced', 152)):
            priced = price_graph(self.graph, cache_profile=profile)
            self.assertEqual(len(priced.prices) - len(base.prices), 1080)
            self.assertEqual(len(base.unpriced) - len(priced.unpriced), 1080)
            q = priced.prices['p00.wg.tile0.invalidate']
            self.assertEqual(q.value, ticks)
            self.assertIn(profile, q.calibration_domain)
            self.assertIn('guest-0.log', q.source)
            self.assertIn('guest-1.log', q.uncertainty)
            self.assertIn('excludes concurrent RSP DMA', q.uncertainty)
        with self.assertRaisesRegex(ValueError, 'cache profile'):
            price_graph(self.graph, cache_profile='guessed')
        event = next(e for e in self.graph.events if e.id == 'p00.wg.tile0.invalidate')
        for changed in (replace(event, source='other'), replace(event, size=None),
                        replace(event, size=Quantity(64, 'byte', 'test', 'fixture'))):
            graph = replace(self.graph, events=tuple(changed if e.id == event.id else e for e in self.graph.events))
            self.assertNotIn(event.id, price_graph(graph, cache_profile='cold-traced').prices)

    def test_tile_epilogue_requires_explicit_profile(self):
        base = price_graph(self.graph)
        event = next(e for e in self.graph.events if e.operation == 'tile_epilogue')
        self.assertNotIn(event.id, base.prices)
        priced = price_graph(self.graph, tile_profile='synthetic-cold')
        self.assertEqual(len(base.unpriced) - len(priced.unpriced), 880)
        q = priced.prices[event.id]
        self.assertEqual(q.value, 563)
        self.assertIn('synthetic-cold', q.calibration_domain)
        self.assertIn('guest-0.log', q.source)
        self.assertIn('guest-1.log', q.uncertainty)
        self.assertIn('synthetic', q.uncertainty)
        both = price_graph(self.graph, tile_profile='synthetic-cold', cache_profile='cold-traced')
        self.assertEqual(len(base.unpriced) - len(both.unpriced), 1960)
        with self.assertRaisesRegex(ValueError, 'tile profile'):
            price_graph(self.graph, tile_profile='guessed')
        for changed in (replace(event, source='other'), replace(event, size=None),
                        replace(event, size=Quantity(64, 'byte', 'test', 'fixture'))):
            graph = replace(self.graph, events=tuple(changed if e.id == event.id else e for e in self.graph.events))
            self.assertNotIn(event.id, price_graph(graph, tile_profile='synthetic-cold').prices)

    def test_attention_cache_profile_and_geometry(self):
        priced = price_graph(self.graph, cache_profile='cold-traced')
        for event_id, ticks in (('p00.attention.key0.invalidate', 367),
                                ('p00.attention.value.first_invalidate', 623)):
            q = priced.prices[event_id]
            self.assertEqual(q.value, ticks)
            self.assertIn('guest-1.log', q.uncertainty)
            event = next(e for e in self.graph.events if e.id == event_id)
            for changed in (replace(event, size=None), replace(event, source='unknown'),
                            replace(event, size=Quantity(128, 'byte', 'test', 'test'))):
                graph = replace(self.graph, events=tuple(changed if e.id == event.id else e for e in self.graph.events))
                self.assertNotIn(event_id, price_graph(graph, cache_profile='cold-traced').prices)

    def test_attention_writeback_profile_requires_geometry(self):
        base = price_graph(self.graph)
        priced = price_graph(self.graph, wb_profile='dirty-traced')
        self.assertEqual(len(base.unpriced) - len(priced.unpriced), 160)
        event_id = 'p00.attention.weights0.writeback'
        q = priced.prices[event_id]
        self.assertEqual(q.value, 394)
        self.assertIn('guest-1.log', q.uncertainty)
        event = next(e for e in self.graph.events if e.id == event_id)
        for changed in (replace(event, size=None), replace(event, source='unknown'),
                        replace(event, size=Quantity(128, 'byte', 'test', 'test'))):
            graph = replace(self.graph, events=tuple(changed if e.id == event.id else e for e in self.graph.events))
            self.assertNotIn(event_id, price_graph(graph, wb_profile='dirty-traced').prices)
        with self.assertRaises(ValueError):
            price_graph(self.graph, wb_profile='guessed')

    def test_attention_unpack_profile_requires_geometry(self):
        base = price_graph(self.graph)
        priced = price_graph(self.graph, unpack_profile='synthetic-cold')
        self.assertEqual(len(base.unpriced) - len(priced.unpriced), 480)
        for event_id, value in (('p00.attention.key0.unpack', 2008),
                                ('p00.attention.value0.unpack_first', 532)):
            q = priced.prices[event_id]
            self.assertEqual(q.value, value)
            self.assertIn('guest-1.log', q.uncertainty)
            event = next(e for e in self.graph.events if e.id == event_id)
            for changed in (replace(event, size=None), replace(event, source='other'),
                            replace(event, size=Quantity(128, 'byte', 'test', 'test'))):
                graph = replace(self.graph, events=tuple(changed if e.id == event.id else e for e in self.graph.events))
                self.assertNotIn(event_id, price_graph(graph, unpack_profile='synthetic-cold').prices)
        with self.assertRaises(ValueError):
            price_graph(self.graph, unpack_profile='unknown')

    def test_sampler_binding_is_strict(self):
        event = next(e for e in self.graph.events if e.id == 'token.sample_t75')
        for changed in (replace(event, size=None), replace(event, source='other'),
                        replace(event, operation='sampler_history')):
            graph = replace(self.graph, events=tuple(changed if e.id == event.id else e for e in self.graph.events))
            result = price_graph(graph)
            self.assertNotIn(event.id, result.prices)
            self.assertTrue(any(item['event_id'] == event.id for item in result.unpriced))

    def test_strict_trace(self):
        data, p = fixture()
        capture = g3_edges.ingest(data, p)
        mapping = {(s.name, s.ident): e.id for s, e in zip(capture.intervals, self.graph.events)}
        joined = join_edges(self.graph, data, p, mapping)
        self.assertEqual(len(joined), len(capture.intervals))
        self.assertTrue(all(x['classification'] == 'inclusive_cpu_observed_wall' for x in joined.values()))
        with self.assertRaises(g3_edges.TraceError): join_edges(self.graph, data, replace(p, trace_sha256='bad'), mapping)
        with self.assertRaises(g3_edges.TraceError): join_edges(self.graph, data, p, {**mapping, ('absent', 9): self.graph.events[10].id})
        with self.assertRaises(g3_edges.TraceError): join_edges(self.graph, data, p, dict(list(mapping.items())[:-1]))
        duplicate = dict(mapping); duplicate[next(iter(duplicate))] = list(duplicate.values())[1]
        with self.assertRaises(g3_edges.TraceError): join_edges(self.graph, data, p, duplicate)
        with self.assertRaises(ValueError): join_edges(self.graph, data, p, mapping, contention='joint')
        broken = data.replace(b'event=67,id=7', b'event=69,id=7')
        with self.assertRaises(g3_edges.TraceError): join_edges(self.graph, broken, resign(broken, p), mapping)


class SoftmaxInSituKvTest(unittest.TestCase):
    def test_kv_scaled_price_is_below_n256_bound_and_monotonic(self):
        from .service_catalog import SOFTMAX_WEIGHT_RECORD
        self.assertEqual(SOFTMAX_WEIGHT_RECORD['in_situ']['ticks_per_head_g3_128tok_mean'], 38937)
        self.assertLess(38937, SOFTMAX_WEIGHT_RECORD['bound_ticks_per_head_n256'])

    def test_affine_softmax_is_derived_and_never_extrapolated(self):
        from .service_catalog import ATTENTION_SOURCE
        from codesign.tick_e2e.spec import Spec as SequenceSpec
        from codesign.tick_e2e.token_sequence import compile_sequence
        graph = compile_sequence(SequenceSpec.from_dict(supported()), 1, first_token=False,
                                 expanded_g3=True, cross_token_prefetch=False)
        event = next(e for e in graph.events if e.operation == 'ordered_softmax_quant'
                     and e.source == ATTENTION_SOURCE and e.size is None)
        normal = price_graph(graph, numerics_profile='synthetic-warm').prices[event.id]
        scaled = price_graph(graph, numerics_profile='synthetic-warm',
                             softmax_kv_positions=191.5).prices[event.id]
        self.assertEqual(normal.evidence_class, 'PHYSICAL-CONSOLE-CAPTURE')
        self.assertEqual(scaled.evidence_class, 'ANALYTIC-from-MEASURED-PHYS')
        self.assertEqual(scaled.value, 38937)
        with self.assertRaisesRegex(ValueError, 'KV counts'):
            price_graph(graph, numerics_profile='synthetic-warm', softmax_kv_positions=318)

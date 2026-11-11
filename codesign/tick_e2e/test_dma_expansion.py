import unittest

from .dma_expansion import expand_g3_gemv, expand_g3_tiled, expand_g3_expert
from .g3_recipe import compile_g3_reference
from .compiler import compile_token_graph
from .spec import Spec
from .test_compiler import supported
from .codec import dumps, loads
from .spec import UnpricedService


class DmaExpansionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = compile_g3_reference()
        cls.graph = expand_g3_gemv(cls.original, 'p00.q')
        cls.events = {e.id: e for e in cls.graph.events}

    def test_canonical_expansion_and_buffers(self):
        e = self.events
        self.assertEqual(('p00.q.submit',), e['p00.q.sp.begin'].prerequisites)
        self.assertEqual(('p00.q.sp.complete',), e['p00.q.execute'].prerequisites)
        self.assertEqual(e['p00.q.execute'].resources, ())
        self.assertIn('ring0.shared@0', e['p00.q.sp.chunk0.weight0'].reads)
        self.assertIn('p00.q.activation@0', e['p00.q.sp.activation_cached'].reads)
        self.assertIn('p00.q.raw@0', e['p00.q.sp.chunk0.output'].writes)
        self.assertEqual(128, sum(x.operation == 'sp_input_dma_weight' and x.id.startswith('p00.q.sp.') for x in self.graph.events))
        self.assertFalse(self.graph.complete)
        with self.assertRaises(UnpricedService):
            self.graph.bind_services({})

    def test_compiler_opt_in_and_codec(self):
        spec = Spec.from_dict(supported())
        graph = compile_token_graph(spec, expand_dma=('p00.q',))
        self.assertEqual(graph, loads(dumps(graph)))
        with self.assertRaises(ValueError):
            compile_token_graph(spec, expand_dma=('p00.q', 'p00.q'))
        with self.assertRaises(TypeError):
            compile_token_graph(spec, expand_dma=['p00.q'])

    def test_tiled_dma_preserves_fences_and_ring(self):
        graph = expand_g3_tiled(self.original, 'p00.wg')
        e = {event.id: event for event in graph.events}
        self.assertEqual(('p00.wg.submit',), e['p00.wg.sp.begin'].prerequisites)
        self.assertIn('ring0.shared@0', e['p00.wg.sp.chunk0.weight0'].reads)
        self.assertEqual(('p00.wg.sp.chunk0.compute7',), e['p00.wg.tile0.compute'].prerequisites)
        self.assertEqual(('p00.wg.tile0.dma',), e['p00.wg.tile0.counter'].prerequisites)
        self.assertEqual(('p00.wg.tile0.counter',), e['p00.wg.sp.chunk1.weight0'].prerequisites)
        self.assertEqual(22 * 8, sum(x.operation == 'sp_input_dma_weight' and x.id.startswith('p00.wg.sp.') for x in graph.events))
        self.assertEqual(graph, loads(dumps(graph)))
        with self.assertRaises(ValueError):
            expand_g3_tiled(graph, 'p00.wg')
        spec = Spec.from_dict(supported())
        compiled = compile_token_graph(spec, expand_dma=('p00.wg',))
        self.assertEqual(graph, compiled)
        both = compile_token_graph(spec, expand_dma=('p00.wg', 'p00.wu'))
        self.assertIn('p00.wu.sp.chunk0.weight0', {event.id for event in both.events})

    def test_expert_queue_expansion_and_overlap(self):
        graph = expand_g3_expert(self.original, 'p00.eg')
        graph = expand_g3_expert(graph, 'p00.eu')
        e = {event.id: event for event in graph.events}
        self.assertEqual(('p00.eg.submit',), e['p00.eg.sp.begin'].prerequisites)
        self.assertEqual(('p00.eu.submit', 'p00.eg.execute'), e['p00.eu.sp.begin'].prerequisites)
        self.assertEqual(('p00.expert_syncpoint',), e['p00.swiglu_shared'].prerequisites)
        self.assertIn('ring0.expert@0', e['p00.eg.sp.chunk0.weight0'].reads)
        self.assertIn('p00.expert_activation@0', e['p00.eu.sp.activation_cached'].reads)
        self.assertIn('p00.eg.raw@0', e['p00.eg.sp.chunk0.output'].writes)
        self.assertEqual(20 * 8, sum(x.operation == 'sp_input_dma_weight' and x.id.startswith('p00.eg.sp.') for x in graph.events))
        self.assertEqual(graph, loads(dumps(graph)))
        with self.assertRaises(ValueError):
            expand_g3_expert(graph, 'p00.eg')
        spec = Spec.from_dict(supported())
        self.assertEqual(graph, compile_token_graph(spec, expand_dma=('p00.eg', 'p00.eu')))

    def test_overlap_variant_integrates_with_ring_and_raw_leases(self):
        spec = Spec.from_dict(supported())
        graph = compile_token_graph(spec, expand_dma=('p00.q',), dma_overlap=True)
        events = {e.id: e for e in graph.events}
        self.assertIn('ring0.shared@0', events['p00.q.sp.chunk0.weight1'].reads)
        self.assertIn('p00.q.raw@0', events['p00.q.sp.chunk0.output'].writes)
        self.assertEqual(128, len([l for l in graph.leases if l.region.startswith('p00.q.sp.weight')]))
        self.assertEqual(graph, loads(dumps(graph)))

    def test_expert_and_tiled_prefetch_overlap(self):
        from .test_sp_gemv_overlap import precedes
        spec = Spec.from_dict(supported())
        graph = compile_token_graph(spec, expand_dma=('p00.eg', 'p00.wg'), dma_overlap=True)
        events = {e.id: e for e in graph.events}
        for prefix in ('p00.eg', 'p00.wg'):
            base = prefix + '.sp.chunk0.'
            self.assertFalse(precedes(events, base + 'weight1', base + 'compute0'))
            self.assertFalse(precedes(events, base + 'compute0', base + 'weight1'))
            self.assertTrue(precedes(events, base + 'compute0', base + 'weight2'))
            self.assertTrue(any(l.region.startswith(prefix + '.sp.weight') for l in graph.leases))
        self.assertIn('p00.wg.tile0.dma', events['p00.wg.tile0.counter'].prerequisites)
        self.assertEqual(graph, loads(dumps(graph)))

    def test_refuses_unknown_or_duplicate_expansion(self):
        for graph, name in ((self.original, 'p00.wg'), (self.original, 'p00.eg'),
                            (self.original, 'p99.q'), (self.graph, 'p00.q')):
            with self.assertRaises(ValueError):
                expand_g3_gemv(graph, name)


if __name__ == '__main__':
    unittest.main()

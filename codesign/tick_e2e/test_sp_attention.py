import unittest
from .codec import dumps, loads
from .compiler import compile_token_graph
from .g3_recipe import compile_g3_reference
from .sp_attention import expand_half
from .spec import Spec
from .test_compiler import supported
from .test_sp_gemv_overlap import precedes


class AttentionDmaTest(unittest.TestCase):
    def test_half_commands_and_ownership(self):
        original = compile_g3_reference()
        graph = expand_half(original, 'p00.attention.key0.half0')
        graph = expand_half(graph, 'p00.attention.value0.execute')
        events = {e.id: e for e in graph.events}
        k = 'p00.attention.key0.half0'
        v = 'p00.attention.value0.execute'
        self.assertEqual(16, sum(e.operation == 'sp_input_dma_attention_bank' and e.id.startswith(k) for e in graph.events))
        self.assertEqual(8, sum(e.operation == 'sp_input_dma_attention_bank' and e.id.startswith(v) for e in graph.events))
        self.assertEqual(512, events[k + '.sp.output'].size.value)
        self.assertEqual(256, events[v + '.sp.output'].size.value)
        self.assertIn('p00.attention.weights0@0', events[v + '.sp.input'].reads)
        self.assertIn('p00.attention.value0.second@0', events[v + '.sp.output'].writes)
        self.assertEqual((k + '.sp.output',), events[k].prerequisites)
        self.assertEqual(graph, loads(dumps(graph)))
        spec = Spec.from_dict(supported())
        self.assertEqual(graph, compile_token_graph(spec, expand_dma=(k, v)))
        with self.assertRaises(ValueError):
            expand_half(graph, k)
        with self.assertRaises(ValueError):
            expand_half(graph, 'p00.attention.key8.half0')

    def test_prefetch_overlap_and_pingpong_lifetimes(self):
        graph = compile_g3_reference()
        key = 'p00.attention.key0.half0'
        graph = expand_half(graph, key, overlap=True)
        events = {e.id: e for e in graph.events}
        base = key + '.sp.'
        self.assertTrue(precedes(events, base + 'prefetch_issue1', base + 'compute0'))
        self.assertTrue(precedes(events, base + 'prefetch_issue1', base + 'bank1'))
        self.assertFalse(precedes(events, base + 'bank1', base + 'compute0'))
        self.assertFalse(precedes(events, base + 'compute0', base + 'bank1'))
        self.assertTrue(precedes(events, base + 'compute0', base + 'bank2'))
        leases = [l for l in graph.leases if l.region.startswith(base + 'bank')]
        self.assertEqual(16, len(leases))
        self.assertEqual(graph, loads(dumps(graph)))
        spec = Spec.from_dict(supported())
        self.assertEqual(graph, compile_token_graph(spec, expand_dma=(key,), dma_overlap=True))
        with self.assertRaises(TypeError):
            expand_half(compile_g3_reference(), key, overlap=1)


if __name__ == '__main__':
    unittest.main()

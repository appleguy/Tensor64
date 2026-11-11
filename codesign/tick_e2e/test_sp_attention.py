import unittest
from dataclasses import replace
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
        self.assertEqual((k + '.sp.input',), events[k + '.sp.vector_load'].prerequisites)
        self.assertEqual((v + '.sp.input',), events[v + '.sp.result_init'].prerequisites)
        for cmd in (k, v):
            self.assertIn(cmd + '.sp.result@0', events[cmd + '.sp.output'].reads)
            self.assertIn(cmd + '.sp.result@0', events[cmd + '.sp.compute0'].writes)
        self.assertIn(v + '.sp.vector@0', events[v + '.sp.compute7'].reads)
        self.assertIn(v + '.sp.result@0', events[v + '.sp.compute0'].reads)
        leases = {l.region: l for l in graph.leases}
        self.assertEqual(k + '.sp.vector_load', leases[k + '.sp.vector'].release)
        self.assertEqual(v + '.sp.compute7', leases[v + '.sp.vector'].release)
        self.assertEqual(v + '.sp.result_init', leases[v + '.sp.result'].acquire)
        for cmd, count in ((k, 16), (v, 8)):
            bank_leases = [l for l in graph.leases if l.region.startswith(cmd + '.sp.bank')]
            self.assertEqual(count, len(bank_leases))
            for i in range(count):
                ref = f'{cmd}.sp.bank{i % 2}@{i // 2}'
                self.assertIn(ref, events[f'{cmd}.sp.bank{i}'].writes)
                self.assertIn(ref, events[f'{cmd}.sp.compute{i}'].reads)
                if i + 2 < count:
                    self.assertTrue(precedes(events, f'{cmd}.sp.compute{i}', f'{cmd}.sp.bank{i+2}'))
        self.assertEqual(graph, loads(dumps(graph)))
        bank0 = next(l for l in graph.leases if l.region == k + '.sp.bank0' and l.generation == 0)
        invalid = tuple(replace(l, release=k + '.sp.bank0') if l == bank0 else l for l in graph.leases)
        with self.assertRaisesRegex(ValueError, 'access outside lease lifetime'):
            replace(graph, leases=invalid)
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

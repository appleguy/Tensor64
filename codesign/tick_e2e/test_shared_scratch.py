import unittest
from dataclasses import replace

from .event_ir import Graph
from .g3_recipe import compile_g3_reference


class SharedScratchTest(unittest.TestCase):
    def test_physical_raw_reused_between_kernels(self):
        g = compile_g3_reference()
        leases = [l for l in g.leases if l.region == 'scratch.raw']
        spans = {(l.acquire, l.release) for l in leases}
        self.assertIn(('p00.q.execute', 'p00.q.unpack'), spans)
        self.assertIn(('p00.attention.key0.half0', 'p00.attention.key7.unpack'), spans)
        self.assertIn(('p00.wg.tile0.dma', 'p00.wg.complete'), spans)
        self.assertNotIn(('p00.eg.execute', 'p00.eg.unpack'), spans)
        self.assertEqual(list(range(len(leases))), [l.generation for l in leases])

    def test_attention_expert_kdots_alias(self):
        graph = compile_g3_reference()
        leases = [l for l in graph.leases if l.region == 'scratch.kdots']
        self.assertEqual(40, len(leases))
        self.assertEqual(('p00.attention.key0.unpack', 'p00.attention.softmax7'),
                         (leases[0].acquire, leases[0].release))
        self.assertEqual(('p00.expert_raw_prepare', 'p00.eu.unpack'),
                         (leases[1].acquire, leases[1].release))
        events = {e.id: e for e in graph.events}
        self.assertIn('scratch.kdots@0', events['p00.attention.softmax0'].reads)
        self.assertIn('scratch.kdots@1', events['p00.eg.execute'].writes)
        from .dma_expansion import expand_g3_expert
        expanded = expand_g3_expert(graph, 'p00.eg')
        events = {e.id: e for e in expanded.events}
        self.assertIn('scratch.kdots@1', events['p00.eg.sp.chunk0.output'].writes)

    def test_unsynchronized_reuse_rejected(self):
        graph = compile_g3_reference()
        events = tuple(replace(e, prerequisites=()) if e.id == 'p00.k.input' else e
                       for e in graph.events)
        with self.assertRaisesRegex(ValueError, 'region reused before prior release'):
            Graph(events, graph.leases, omissions=graph.omissions)


if __name__ == '__main__':
    unittest.main()

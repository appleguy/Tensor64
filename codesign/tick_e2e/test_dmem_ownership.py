import unittest
from dataclasses import replace

from .dma_expansion import expand_g3_expert, expand_g3_gemv
from .event_ir import Graph
from .g3_recipe import compile_g3_reference
from .sp_attention import expand_half
from .spec import Spec
from .test_compiler import supported
from .token_sequence import compile_sequence


class DmemOwnershipTest(unittest.TestCase):
    def test_command_and_tiled_epochs(self):
        g = compile_g3_reference()
        leases = [l for l in g.leases if l.region == 'scratch.sp_dmem']
        self.assertEqual(823, len(leases))
        spans = {(l.acquire, l.release) for l in leases}
        self.assertIn(('p00.q.execute', 'p00.q.execute'), spans)
        self.assertIn(('p00.wg.init_done', 'p00.wg.rsp_done'), spans)
        self.assertIn(('p00.attention.key0.half0', 'p00.attention.key0.half0'), spans)
        damaged = list(g.leases)
        i = next(i for i, l in enumerate(damaged) if l.region == 'scratch.sp_dmem' and l.acquire == 'p00.q.execute')
        damaged[i] = replace(damaged[i], release='p00.k.unpack')
        with self.assertRaisesRegex(ValueError, 'region reused before prior release'):
            Graph(g.events, tuple(damaged), omissions=g.omissions)

    def test_expansion_extends_physical_command_lease(self):
        g = compile_g3_reference()
        for fn, name, begin in ((expand_g3_gemv, 'p00.q', 'p00.q.sp.begin'),
                                (expand_g3_expert, 'p00.eg', 'p00.eg.sp.begin'),
                                (expand_half, 'p00.attention.key0.half0', 'p00.attention.key0.half0.sp.input')):
            g = fn(g, name)
            l = next(l for l in g.leases if l.region == 'scratch.sp_dmem' and l.acquire == begin)
            events = {e.id: e for e in g.events}
            self.assertIn(f'scratch.sp_dmem@{l.generation}', events[begin].writes)
            self.assertIn(f'scratch.sp_dmem@{l.generation}', events[l.release].reads)

    def test_sequence_uses_same_physical_dmem(self):
        graph = compile_sequence(Spec.from_dict(supported()), 2)
        leases = [l for l in graph.leases if l.region == 'scratch.sp_dmem']
        self.assertEqual(1646, len(leases))
        self.assertEqual(list(range(1646)), [l.generation for l in leases])


if __name__ == '__main__':
    unittest.main()

import unittest
from .codec import dumps, loads
from .compiler import compile_token_graph
from .dma_expansion import expand_g3_gemv
from .g3_recipe import compile_g3_reference
from .resident_assets import attach
from .spec import Spec
from .test_compiler import supported


class ResidentAssetsTest(unittest.TestCase):
    def test_setup_witness_and_expansion_in_either_order(self):
        base = compile_g3_reference()
        before = expand_g3_gemv(attach(base), 'token.rank_a')
        after = attach(expand_g3_gemv(base, 'token.rank_a'))
        for graph in (before, after):
            e = {x.id: x for x in graph.events}
            self.assertIn('token.asset_ready.head_a', e['token.rank_a.sp.begin'].prerequisites)
            weights = [x for x in graph.events if x.id.startswith('token.rank_a.sp.')
                       and x.operation in ('sp_input_dma_weight', 'sp_input_dma_scales_2d')]
            self.assertTrue(weights)
            self.assertTrue(all('resident.head_a@0' in x.reads for x in weights))
            self.assertIn('resident.head_a@0', e['token.rank_a.execute'].reads)
            self.assertFalse(graph.complete)
            self.assertEqual(graph, loads(dumps(graph)))
        with self.assertRaises(ValueError):
            attach(attach(base))

    def test_compiler_option(self):
        graph = compile_token_graph(Spec.from_dict(supported()), resident_assets=True)
        self.assertEqual(5, sum(l.region.startswith('resident.') for l in graph.leases))
        by = {e.id: e for e in graph.events}
        self.assertIn('resident.router@0', by['token.router_next'].reads)
        self.assertIn('resident.engram_norms@0', by['token.engram_apply'].reads)
        initial = compile_token_graph(Spec.from_dict(supported()), first_token=True, resident_assets=True)
        by = {e.id: e for e in initial.events}
        self.assertIn('resident.router@0', by['token.initial_router'].reads)
        self.assertIn('token.asset_ready.router', by['token.initial_router'].prerequisites)
        with self.assertRaises(TypeError):
            compile_token_graph(Spec.from_dict(supported()), resident_assets=1)

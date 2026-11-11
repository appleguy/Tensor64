import unittest

from .cart_staging import stage, stage_resident
from .codec import dumps, loads
from .event_ir import Event, Graph
from .g3_recipe import compile_g3_reference
from .dma_expansion import expand_g3_gemv, expand_g3_expert, expand_g3_tiled
from .resident_assets import attach
from .spec import Spec
from .test_compiler import supported
from .token_sequence import compile_sequence


class CartStagingTest(unittest.TestCase):
    def test_explicit_cart_head_and_buffer_lifetime(self):
        original = compile_g3_reference()
        g = stage(original, name='rank_b', consumers=('token.rank_b.execute',),
                  release='token.rank_b.execute', size=1056768,
                  source='benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:g3_setup')
        events = {e.id: e for e in g.events}
        self.assertIn('cart_stage.rank_b.invalidate', events['token.rank_b.execute'].prerequisites)
        self.assertIn('cart_stage.rank_b@0', events['token.rank_b.execute'].reads)
        self.assertEqual(1056768, events['cart_stage.rank_b.transfer'].size.value)
        self.assertEqual(g, loads(dumps(g)))
        self.assertFalse(g.complete)

    def test_expanded_gemv_stages_before_dma_not_after_it(self):
        original = expand_g3_gemv(compile_g3_reference(), 'token.rank_a', overlap=True)
        graph = stage(original, name='rank_a', consumers=('token.rank_a.execute',),
                      release='token.rank_a.execute', size=33024, source='asset source')
        events = {e.id: e for e in graph.events}
        self.assertIn('cart_stage.rank_a.invalidate', events['token.rank_a.sp.begin'].prerequisites)
        self.assertNotIn('cart_stage.rank_a.invalidate', events['token.rank_a.execute'].prerequisites)
        readers = [e for e in graph.events if e.id.startswith('token.rank_a.sp.') and
                   e.operation in ('sp_input_dma_weight', 'sp_input_dma_scales_2d')]
        self.assertTrue(readers)
        self.assertTrue(all('cart_stage.rank_a@0' in e.reads for e in readers))
        self.assertEqual(graph, loads(dumps(graph)))
        staged_first = stage(compile_g3_reference(), name='rank_a', consumers=('token.rank_a.execute',),
                             release='token.rank_a.execute', size=33024, source='asset source')
        expanded = expand_g3_gemv(staged_first, 'token.rank_a', overlap=True)
        dma = [e for e in expanded.events if e.id.startswith('token.rank_a.sp.') and
               e.operation in ('sp_input_dma_weight', 'sp_input_dma_scales_2d')]
        self.assertTrue(dma)
        self.assertTrue(all('cart_stage.rank_a@0' in e.reads for e in dma))

    def test_expert_and_tiled_dma_both_refinement_orders(self):
        cases = ((expand_g3_expert, 'p00.eg', 'p00.eg.execute', 'p00.eg.execute'),
                 (expand_g3_tiled, 'p00.wg', 'p00.wg.tile0.compute', 'p00.wg.complete'))
        for expand, prefix, consumer, release in cases:
            with self.subTest(prefix=prefix):
                base = compile_g3_reference()
                args = dict(name='weights', consumers=(consumer,), release=release,
                            size=512, source='scenario source')
                graphs = (stage(expand(base, prefix, overlap=True), **args),
                          expand(stage(base, **args), prefix, overlap=True))
                for graph in graphs:
                    events = {e.id: e for e in graph.events}
                    self.assertIn('cart_stage.weights.invalidate', events[prefix + '.sp.begin'].prerequisites)
                    readers = [e for e in graph.events if e.id.startswith(prefix + '.sp.') and
                               e.operation in ('sp_input_dma_weight', 'sp_input_dma_scales_2d')]
                    self.assertTrue(readers)
                    self.assertTrue(all('cart_stage.weights@0' in e.reads for e in readers))
        with self.assertRaises(ValueError):
            stage(compile_g3_reference(), name='bad', consumers=('p00.wg.tile1.compute',),
                  release='p00.wg.complete', size=512, source='scenario source')

    def test_stage_existing_resident_allocation_across_tokens(self):
        base = compile_sequence(Spec.from_dict(supported()), 2, resident_assets=True)
        graph = stage_resident(base, asset='head_a', size=33024, source='scenario source')
        events = {e.id: e for e in graph.events}
        leases = [l for l in graph.leases if l.region == 'resident.head_a']
        self.assertEqual(1, len(leases))
        self.assertEqual('cart_stage.resident_head_a.prepare', leases[0].acquire)
        self.assertEqual('t1.token.rank_a.execute', leases[0].release)
        transfer = events['cart_stage.resident_head_a.transfer']
        self.assertEqual(('resident.head_a@0',), transfer.writes)
        self.assertIn('guest_binding.h:G3_AC', transfer.size.source)
        with self.assertRaisesRegex(ValueError, 'source asset extent'):
            stage_resident(base, asset='head_a', size=512, source='src')
        self.assertEqual(('cart_stage.resident_head_a.invalidate',), events['t0.token.asset_ready.head_a'].prerequisites)
        self.assertIn('resident.head_a@0', events['t1.token.rank_a.execute'].reads)
        self.assertEqual(graph, loads(dumps(graph)))
        with self.assertRaises(ValueError):
            stage_resident(graph, asset='head_a', size=33024, source='src')
        with self.assertRaises(ValueError):
            stage_resident(compile_g3_reference(), asset='head_a', size=33024, source='src')

    def test_all_resident_source_extents(self):
        graph = attach(compile_g3_reference())
        for asset, size in (('head_a', 33024), ('head_b', 1056768), ('engram', 264192)):
            result = stage_resident(graph, asset=asset, size=size, source='scenario')
            transfer = next(e for e in result.events if e.id == 'cart_stage.resident_' + asset + '.transfer')
            self.assertEqual(size, transfer.size.value)
            self.assertEqual('SOURCE-CODE', transfer.size.evidence_class)

    def test_stage_resident_expanded_dma(self):
        graph = stage_resident(attach(expand_g3_gemv(compile_g3_reference(), 'token.rank_a')),
                               asset='head_a', size=33024, source='scenario source')
        readers = [e for e in graph.events if e.id.startswith('token.rank_a.sp.') and
                   e.operation in ('sp_input_dma_weight', 'sp_input_dma_scales_2d')]
        self.assertTrue(readers)
        self.assertTrue(all('resident.head_a@0' in e.reads for e in readers))

    def test_invalid_release_and_duplicate(self):
        e = (Event('a', 'compute', (), (), 'src'), Event('b', 'compute', (), (), 'src'))
        g = Graph(e)
        with self.assertRaisesRegex(ValueError, 'release does not follow'):
            stage(g, name='x', consumers=('a',), release='b', size=8, source='src')
        s = stage(g, name='x', consumers=('a',), release='a', size=8, source='src')
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            stage(s, name='x', consumers=('a',), release='a', size=8, source='src')
        with self.assertRaises(ValueError):
            stage(g, name='x', consumers=('a',), release='a', size=0, source='src')


if __name__ == '__main__':
    unittest.main()

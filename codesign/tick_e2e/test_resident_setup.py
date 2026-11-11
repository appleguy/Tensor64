import unittest
from .codec import dumps, loads
from .g3_recipe import compile_g3_reference
from .resident_assets import attach
from .token_sequence import compile_sequence
from .spec import Spec
from .test_compiler import supported
from .resident_setup import stage_head, stage_engram, stage_router, stage_engram_norms


class ResidentSetupTest(unittest.TestCase):
    def test_source_head_load_and_slices(self):
        graph = stage_head(attach(compile_g3_reference()), rom_base=0x1000fff0)
        events = {e.id: e for e in graph.events}
        chunks = [e for e in graph.events if e.operation == 'head_setup_pi_chunk']
        self.assertEqual(16, chunks[0].size.value)
        self.assertEqual(('head_setup.chunk_prepare0',), chunks[0].prerequisites)
        self.assertEqual(('cpu',), events['head_setup.dfs_lookup'].resources)
        self.assertEqual(33024 + 1056768, sum(e.size.value for e in chunks))
        self.assertTrue(all(e.size.value <= 65536 for e in chunks))
        self.assertTrue(any(len(e.writes) == 2 for e in chunks))
        self.assertEqual((chunks[-1].id,), events['head_setup.invalidate'].prerequisites)
        self.assertIn('head_setup.invalidate', events['token.begin'].prerequisites)
        for name in ('head_a', 'head_b'):
            self.assertEqual(('head_setup.invalidate',), events['token.asset_ready.' + name].prerequisites)
        self.assertEqual(graph, loads(dumps(graph)))
        self.assertFalse(graph.complete)
        with self.assertRaises(ValueError):
            stage_head(graph, rom_base=0x10000000)

    def test_engram_and_head_load_in_source_order_either_refinement_order(self):
        base = attach(compile_g3_reference())
        scenarios = (stage_engram(stage_head(base, rom_base=0x1000fff0), rom_base=0x1100fff0),
                     stage_head(stage_engram(base, rom_base=0x1100fff0), rom_base=0x1000fff0))
        for graph in scenarios:
            events = {e.id: e for e in graph.events}
            chunks = [e for e in graph.events if e.operation == 'engram_setup_pi_chunk']
            self.assertEqual(16, chunks[0].size.value)
            self.assertEqual(264192, sum(e.size.value for e in chunks))
            self.assertTrue(all(e.writes == ('resident.engram@0',) for e in chunks))
            self.assertIn('engram_setup.invalidate', events['head_setup.dfs_lookup'].prerequisites)
            self.assertIn('engram_setup.invalidate', events['token.begin'].prerequisites)
            self.assertIn('head_setup.invalidate', events['token.begin'].prerequisites)
            self.assertEqual(graph, loads(dumps(graph)))
        for bad in (0, -1, True, 0xfffffff0):
            with self.assertRaises(ValueError):
                stage_engram(base, rom_base=bad)
        with self.assertRaises(ValueError):
            stage_engram(scenarios[0], rom_base=0x11000000)

    def test_norms_load_and_native_conversion_in_both_orders(self):
        base = stage_engram(attach(compile_g3_reference()), rom_base=0x1200fff0)
        graphs = (stage_head(stage_engram_norms(base, rom_base=0x1300fff0), rom_base=0x1100fff0),
                  stage_engram_norms(stage_head(base, rom_base=0x1100fff0), rom_base=0x1300fff0))
        for graph in graphs:
            events = {e.id: e for e in graph.events}
            chunks = [e for e in graph.events if e.operation == 'norm_setup_pi_chunk']
            self.assertEqual([16, 4080], [e.size.value for e in chunks])
            self.assertEqual(('setup.engram_norms_raw@0',), chunks[0].writes)
            self.assertIn('setup.engram_norms_raw@0', events['norm_setup.convert'].reads)
            self.assertIn('resident.engram_norms@0', events['norm_setup.convert'].writes)
            self.assertIn('norm_setup.convert', events['head_setup.dfs_lookup'].prerequisites)
            self.assertIn('resident.engram_norms@0', events['token.engram_apply'].reads)
            raw = next(l for l in graph.leases if l.region == 'setup.engram_norms_raw')
            self.assertEqual('token.bookkeeping_and_sync', raw.release)
            self.assertEqual(graph, loads(dumps(graph)))
        with self.assertRaises(ValueError):
            stage_engram_norms(attach(compile_g3_reference()), rom_base=0x13000000)

    def test_raw_norms_remains_allocated_across_tokens(self):
        base = compile_sequence(Spec.from_dict(supported()), 2, resident_assets=True)
        graph = stage_engram_norms(stage_engram(base, rom_base=0x12000000),
                                   rom_base=0x13000000)
        raw = next(l for l in graph.leases if l.region == 'setup.engram_norms_raw')
        self.assertEqual('t1.token.bookkeeping_and_sync', raw.release)
        self.assertIn('raw Engram norms allocation remains live beyond the observed token sequence',
                      graph.omissions)
        self.assertEqual(graph, loads(dumps(graph)))

    def test_router_setup_load_native_and_initial_route(self):
        base = stage_head(attach(compile_g3_reference(first_token=True)), rom_base=0x1000fff0)
        graph = stage_router(base, rom_base=0x1200fff0)
        e = {x.id: x for x in graph.events}
        chunks = [x for x in graph.events if x.operation == 'router_setup_pi_chunk']
        self.assertEqual(16, chunks[0].size.value)
        self.assertEqual(208896, sum(x.size.value for x in chunks))
        self.assertTrue(all(x.writes == ('resident.router@0',) for x in chunks))
        self.assertEqual(('head_setup.invalidate',), e['router_setup.dfs_lookup'].prerequisites)
        self.assertEqual(('router_setup.invalidate',), e['router_setup.native'].prerequisites)
        self.assertEqual(('router_setup.native',), e['router_setup.initial_route'].prerequisites)
        self.assertEqual(('router_setup.initial_route',), e['token.setup_routes_published'].prerequisites)
        self.assertIn('router_setup.initial_route', e['token.begin'].prerequisites)
        self.assertEqual(graph, loads(dumps(graph)))
        self.assertFalse(graph.complete)
        with self.assertRaises(ValueError):
            stage_router(graph, rom_base=0x12000000)
        with self.assertRaises(ValueError):
            stage_router(attach(compile_g3_reference()), rom_base=0x12000000)

    def test_invalid_addresses_and_missing_residency(self):
        graph = attach(compile_g3_reference())
        unaligned = stage_head(graph, rom_base=0x10000001)
        first = next(e for e in unaligned.events if e.operation == 'head_setup_pi_chunk')
        self.assertEqual(65535, first.size.value)
        for base in (0x0fffffff, 0x137f0000, 0x13fd0000, True):
            with self.assertRaises(ValueError):
                stage_head(graph, rom_base=base)
        with self.assertRaises(ValueError):
            stage_head(compile_g3_reference(), rom_base=0x10000000)

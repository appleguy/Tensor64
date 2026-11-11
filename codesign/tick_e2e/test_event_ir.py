import unittest
from dataclasses import replace

from codesign.tick_e2e.event_ir import Event, Graph, Lease, IncompleteGraphError
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.g3_recipe import compile_g3_reference
from codesign.tick_e2e.kernels import Kernel, KernelRegistry
from codesign.tick_e2e.spec import UnpricedService


class EventIRTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = compile_g3_reference()
        cls.events = {e.id: e for e in cls.graph.events}

    def test_recurrence_and_routing(self):
        loads = [e for e in self.graph.events if e.operation == 'pi_weight']
        self.assertEqual(len(loads), 20)
        self.assertEqual(sum(e.size.value for e in loads), 13786880)
        for k in range(10):
            allowed = self.events[f'load{k:02d}.expert_allowed']
            self.assertIn(f'load{k:02d}.expert_address', allowed.prerequisites)
            self.assertIn('token.prior_routes_published',
                          self.events[f'load{k:02d}.expert_address'].prerequisites)
        self.assertIn('p02.shared_retired', self.events['load03.shared'].prerequisites)
        self.assertIn('p02.retired', self.events['load03.expert_allowed'].prerequisites)
        self.assertIn('load00.cache_finalize', self.events['pass02.ready'].prerequisites)
        self.assertIn('load00.expert', self.events['load00.cache_finalize'].prerequisites)

    def test_first_token_route_initialization(self):
        graph = compile_g3_reference(first_token=True)
        events = {event.id: event for event in graph.events}
        self.assertNotIn('token.prior_routes_published', events)
        self.assertIn('token.initial_router', events['token.initial_routes_published'].prerequisites)
        self.assertIn('token.initial_routes_published', events['load00.expert_address'].prerequisites)
        with self.assertRaises(ValueError):
            compile_g3_reference(first_token=1)

    def test_fences_and_reduction_order(self):
        self.assertIn('p00.q.execute', self.events['p00.q.invalidate'].prerequisites)
        self.assertIn('p00.q.invalidate', self.events['p00.q.unpack'].prerequisites)
        self.assertIn('p00.wg.tile0.dma', self.events['p00.wg.tile0.counter'].prerequisites)
        self.assertIn('p00.wg.tile0.epilogue', self.events['p00.wg.tile1.epilogue'].prerequisites)
        self.assertIn('token.rank_a.complete', self.events['token.head_rank_quant'].prerequisites)
        self.assertIn('token.head_rank_quant', self.events['token.rank_b.input'].prerequisites)

    def test_runtime_route_engram_and_kv(self):
        self.assertIn('p00.shared_retired', self.events['token.router_input'].prerequisites)
        self.assertIn('token.next_routes_published', self.events['p00.expert_requant'].prerequisites)
        self.assertIn('p00.expert_requant', self.events['p00.eg.invalidate'].prerequisites)
        self.assertIn('p00.eu.unpack', self.events['p00.swiglu_expert'].prerequisites)
        self.assertIn('p00.expert_sync_done', self.events['p00.shared_down_quant'].prerequisites)
        self.assertIn('p00.eu.execute', self.events['p00.expert_sync_done'].prerequisites)
        self.assertIn('token.engram_apply', self.events['pass01.ready'].prerequisites)
        self.assertIn('p00.retired', self.events['token.engram_cpu'].prerequisites)
        self.assertIn('p00.k.execute', self.events)
        self.assertIn('p00.v.execute', self.events)
        self.assertNotIn('p02.k.execute', self.events)
        self.assertNotIn('p02.v.execute', self.events)
        self.assertIn('p00.kv_store', self.events)
        self.assertNotIn('p02.kv_store', self.events)
        self.assertIn('p00.step_embedding', self.events['p00.norm_q'].prerequisites)
        self.assertIn('p00.attention_residual', self.events['p00.norm_ffn'].prerequisites)
        self.assertIn('p00.expert_down_quant', self.events['p00.ed.input'].prerequisites)
        self.assertIn('p00.ffn_residual', self.events['p00.retired'].prerequisites)
        self.assertIn('token.history_observe', self.events['token.bookkeeping_and_sync'].prerequisites)
        self.assertIn('token.sample_t75', self.events['token.history_observe'].prerequisites)
        self.assertIn('token.final_norm_quant', self.events['token.rank_a.input'].prerequisites)
        self.assertIn('token.runtime_end', self.events['token.final_norm_quant'].prerequisites)
        self.assertIn('token.logits_and_argmax', self.events['token.sample_t75'].prerequisites)

    def test_reuse_leases_are_verified(self):
        self.assertEqual(len([lease for lease in self.graph.leases if lease.region.startswith('ring')]), 20)
        self.assertIn('p00.wg.tile0.dma', self.events)
        self.assertIn('p00.wg.tile0.counter', self.events)
        self.assertIn('ring0.shared@0', self.events['p00.wg.tile0.compute'].reads)
        self.assertTrue(self.graph.omissions)
        self.assertEqual(self.events['load00.shared'].writes, ('ring0.shared@0',))
        self.assertIn('ring0.shared@0', self.events['p00.q.execute'].reads)
        self.assertIn('ring0.expert@0', self.events['p00.eg.execute'].reads)
        bad_read = list(self.graph.events)
        ridx = next(i for i, event in enumerate(bad_read) if event.id == 'p03.q.execute')
        bad_read[ridx] = replace(bad_read[ridx], reads=('ring0.shared@0',))
        with self.assertRaisesRegex(ValueError, 'outside lease lifetime'):
            Graph(tuple(bad_read), self.graph.leases)
        altered = list(self.graph.events)
        idx = next(i for i, event in enumerate(altered) if event.id == 'load03.shared')
        altered[idx] = replace(altered[idx], prerequisites=('token.input_decode',))
        with self.assertRaisesRegex(ValueError, 'region reused'):
            Graph(tuple(altered), self.graph.leases)

    def test_many_accesses_require_both_lifetime_paths(self):
        start = Event('start', 'fence', (), (), 'fixture')
        readers = tuple(Event(f'r{i}', 'read', ('start',), (), 'fixture', reads=('r@0',))
                        for i in range(5))
        end = Event('end', 'fence', tuple(e.id for e in readers), (), 'fixture')
        unrelated = Event('unrelated', 'fence', (), (), 'fixture')
        graph = (start, *readers, end, unrelated)
        Graph(graph, (Lease('r', 0, 'start', 'end'),))
        before_acquire = tuple(replace(e, prerequisites=('unrelated',)) if e.id == 'r3' else e for e in graph)
        with self.assertRaisesRegex(ValueError, 'outside lease lifetime'):
            Graph(before_acquire, (Lease('r', 0, 'start', 'end'),))
        after_release = tuple(replace(e, prerequisites=tuple(x for x in e.prerequisites if x != 'r3'))
                              if e.id == 'end' else e for e in graph)
        with self.assertRaisesRegex(ValueError, 'outside lease lifetime'):
            Graph(after_release, (Lease('r', 0, 'start', 'end'),))

    def test_invalid_graph_and_unpriced(self):
        with self.assertRaises(UnpricedService):
            self.graph.bind_services({})
        price = Quantity(1, 'cp0_tick', 'fixture', 'fixture')
        prices = {e.service_ref: price for e in self.graph.events if e.service_ref}
        with self.assertRaises(IncompleteGraphError):
            self.graph.bind_services(prices)
        with self.assertRaises(ValueError):
            Graph((Event('a', 'x', (), (), '  '),))
        with self.assertRaises(ValueError):
            Graph((Event('a', 'x', (), (), 'test', size=Quantity(1, 'cp0_tick', 'test', 'test')),))
        with self.assertRaises(ValueError):
            Graph([Event('a', 'x', (), (), 'test')])
        a = Event('a', 'x', ('b',), (), 'test')
        b = Event('b', 'x', ('a',), (), 'test')
        with self.assertRaises(ValueError):
            Graph((a, b))
        with self.assertRaises(ValueError):
            Graph((replace(a, prerequisites=('missing',)),))
        registry = KernelRegistry(); kernel = Kernel('x', '1', 'source', 'shape', lambda: 1)
        registry.register(kernel)
        self.assertEqual(registry.expand('x'), 1)
        self.assertEqual(registry.get('x').source, 'source')
        with self.assertRaises(ValueError):
            registry.register(kernel)
        with self.assertRaises(ValueError):
            Kernel('x', '1', '', 'shape', lambda: 1)
        with self.assertRaises(UnpricedService):
            registry.expand('missing')


if __name__ == '__main__':
    unittest.main()

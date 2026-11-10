import unittest
from dataclasses import replace

from codesign.tick_e2e.event_ir import Event, Graph
from codesign.tick_e2e.g3_recipe import KernelRegistry, compile_g3_reference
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
        self.assertIn('load00.expert', self.events['pass02.ready'].prerequisites)

    def test_fences_and_reduction_order(self):
        self.assertIn('p00.q.rsp0', self.events['p00.q.sp0'].prerequisites)
        self.assertIn('p00.q.sp0', self.events['p00.q.epi0'].prerequisites)
        self.assertIn('p00.q.epi0', self.events['p00.q.epi1'].prerequisites)
        self.assertIn('token.rank_a.complete', self.events['token.head_rank_quant'].prerequisites)
        self.assertIn('token.head_rank_quant', self.events['token.rank_b.rsp0'].prerequisites)

    def test_invalid_graph_and_unpriced(self):
        with self.assertRaises(UnpricedService):
            self.graph.bind_services({})
        a = Event('a', 'x', ('b',), (), 'test')
        b = Event('b', 'x', ('a',), (), 'test')
        with self.assertRaises(ValueError):
            Graph((a, b))
        with self.assertRaises(ValueError):
            Graph((replace(a, prerequisites=('missing',)),))
        registry = KernelRegistry(); registry.register('x', lambda: 1)
        with self.assertRaises(ValueError):
            registry.register('x', lambda: 2)
        with self.assertRaises(ValueError):
            registry.expand('missing')


if __name__ == '__main__':
    unittest.main()

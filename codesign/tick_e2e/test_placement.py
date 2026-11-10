import unittest

from codesign.tick_e2e.event_ir import Event, Graph
from codesign.tick_e2e.placement import Buffer, solve, verify


def graph():
    return Graph(tuple(Event(str(i), 'fence', (str(i-1),) if i else (), (), 'test') for i in range(4)))


class PlacementTests(unittest.TestCase):
    def test_lifetime_and_independent_checker(self):
        g = graph(); order = ['0', '1', '2', '3']
        b = [Buffer('a', 8, 8, '0', '1'), Buffer('b', 8, 8, '2', '3')]
        p = solve(g, order, b, 8)
        self.assertEqual(p, {'a': 0, 'b': 0})
        with self.assertRaises(ValueError):
            verify(g, order, [b[0], Buffer('b', 8, 8, '1', '3')], 8, p)
        with self.assertRaises(ValueError):
            solve(g, order, [Buffer('code', 8, 8, '0', '3', code=True)], 8)

    def test_highs_static_optimum(self):
        import highspy
        g = graph(); order = ['0', '1', '2', '3']
        # All objects live together; capacity is exactly a knapsack constraint.
        b = [Buffer('a', 6, 1, '0', '3', True), Buffer('b', 4, 1, '0', '3', True), Buffer('c', 3, 1, '0', '3', True)]
        p = solve(g, order, b, 8)
        h = highspy.Highs(); h.setOptionValue('output_flag', False)
        x = [h.addBinary() for _ in b]
        h.addConstr(sum(o.size * v for o, v in zip(b, x)) <= 8)
        h.maximize(sum(o.size * v for o, v in zip(b, x)))
        self.assertEqual(sum(o.size for o in b) - verify(g, order, b, 8, p), round(h.getObjectiveValue()))


class IntegrationTests(unittest.TestCase):
    def test_lease_binding_and_actual_ledger_when_available(self):
        import json
        import os
        from codesign.tick_e2e.event_ir import Lease
        from codesign.tick_e2e.placement import buffers_from_leases, visitor_static_buffers
        g0 = graph()
        g = Graph(g0.events, (Lease('ring', 0, '0', '1'), Lease('ring', 1, '2', '3')))
        buffers = buffers_from_leases(g, {'ring': (8, 8)})
        p = solve(g, ['0', '1', '2', '3'], buffers, 8)
        self.assertEqual(list(p.values()), [0, 0])
        path = os.environ.get('T64_VISITOR_LEDGER')
        if path:
            with open(path) as f:
                ledger = json.load(f)
            static, heap = visitor_static_buffers(ledger, '0', '3')
            result = solve(g, ['0', '1', '2', '3'], static, ledger['total_bytes'])
            self.assertEqual(verify(g, ['0', '1', '2', '3'], static, ledger['total_bytes'], result), 0)
            self.assertEqual(sum(x.size for x in static) + heap['size_bytes'], ledger['total_bytes'])
            self.assertGreater(heap['sampled_used_bytes'], 0)

    def test_residency_alternative_is_explicit_and_unpriced(self):
        from codesign.tick_e2e.placement import attach_residency_alternative, residency_choices
        from codesign.tick_e2e.service_catalog import price_graph
        g = attach_residency_alternative(graph(), name='weights', consumer='2', size=32, source='asset')
        events = {e.id: e for e in g.events}
        self.assertEqual(events['placement.weights.cart'].size.value, 32)
        self.assertIn('placement.weights.cart', events['2'].prerequisites)
        self.assertIn('placement.weights.resident', events['2'].prerequisites)
        self.assertTrue(any(x['event_id'] == 'placement.weights.cart' for x in price_graph(g).unpriced))
        self.assertEqual(residency_choices([Buffer('weights', 32, 1, '0', '3', True)], {'weights': None}),
                         {'placement.weights': 'cart'})

    def test_g3_reference_static_ledger(self):
        import json
        import os
        from graphlib import TopologicalSorter
        from codesign.tick_e2e.g3_recipe import compile_g3_reference
        from codesign.tick_e2e.placement import buffers_from_leases, visitor_static_buffers
        path = os.environ.get('T64_VISITOR_LEDGER')
        if not path:
            self.skipTest('set T64_VISITOR_LEDGER to regenerated visitor ledger')
        g = compile_g3_reference()
        order = tuple(TopologicalSorter({e.id: e.prerequisites for e in g.events}).static_order())
        with open(path) as f:
            ledger = json.load(f)
        static, heap = visitor_static_buffers(ledger, order[0], order[-1])
        witness = solve(g, order, static, ledger['total_bytes'])
        self.assertEqual(verify(g, order, static, ledger['total_bytes'], witness), 0)
        self.assertEqual(sum(b.size for b in static) + heap['size_bytes'], ledger['total_bytes'])
        first = g.leases[0]
        event = next(e for e in g.events if e.id == first.acquire)
        self.assertIsNotNone(event.size)
        ring = buffers_from_leases(g, {first.region: (event.size.value, 1)})
        self.assertTrue(ring)
        self.assertEqual(ring[0].birth, first.acquire)
        self.assertEqual(ring[0].last_use, first.release)


if __name__ == '__main__': unittest.main()

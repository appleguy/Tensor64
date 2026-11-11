import unittest

from .cpsat import project_fixed_choices, solve
from .event_ir import Event, Graph
from .inventory import Quantity
from .replay import replay
from .spec import UnpricedService
from .verify_schedule import verify_schedule


class CPSATTest(unittest.TestCase):
    def test_fixed_choices_and_replay(self):
        graph = Graph((
            Event('a', 'work', (), ('cpu',), 'test', 'cpu'),
            Event('b', 'transfer', (), ('pi',), 'test', 'pi', alt_group='path', alt_choice='cart'),
            Event('c', 'resident', (), (), 'test', alt_group='path', alt_choice='resident'),
            Event('d', 'work', ('a', 'b', 'c'), ('rsp',), 'test', 'rsp'),
        ), complete=True)
        prices = {k: Quantity(v, 'cp0_tick', 'fixture', 'fixture') for k, v in [('cpu', 3), ('pi', 5), ('rsp', 2)]}
        for choice in ('cart', 'resident'):
            choices = {'path': choice}
            result = solve(graph, prices, choices=choices)
            self.assertTrue(result.optimal)
            self.assertEqual(result.objective_bound, result.makespan)
            self.assertEqual(result.makespan, max(s.end for s in replay(graph, prices, choices=choices)))
            self.assertEqual(result.makespan, verify_schedule(project_fixed_choices(graph, choices), prices, result.witness))
        self.assertEqual(solve(graph, {'cpu': prices['cpu'], 'rsp': prices['rsp']}, choices={'path': 'resident'}).makespan, 5)
        with self.assertRaises(UnpricedService):
            solve(graph, {}, choices={'path': 'cart'})
        result = solve(graph, prices)
        self.assertEqual(result.choices, {'path': 'resident'})
        self.assertEqual(result.makespan, 5)
        with self.assertRaises(UnpricedService):
            solve(graph, {'cpu': prices['cpu'], 'rsp': prices['rsp']})

    def test_joint_timed_placement_serializes_shared_capacity(self):
        from .placement import Buffer, verify_joint_placement
        g = Graph((Event('a', 'work', (), ('cpu',), 'test', 'a'),
                   Event('b', 'work', (), ('pi',), 'test', 'b')), complete=True)
        prices = {k: Quantity(3, 'cp0_tick', 'test', 'test') for k in ('a', 'b')}
        buffers = [Buffer('a', 8, 8, 'a', 'a'), Buffer('b', 8, 8, 'b', 'b')]
        concurrent = solve(g, prices, buffers=buffers, capacity=16)
        self.assertEqual(concurrent.makespan, 3)
        serialized = solve(g, prices, buffers=buffers, capacity=8)
        self.assertEqual(serialized.makespan, 7)  # closed release/acquire boundary
        self.assertEqual(serialized.placement, {'a': 0, 'b': 0})
        with self.assertRaisesRegex(ValueError, 'timed live address alias'):
            verify_joint_placement(g, prices, concurrent.witness, buffers, 8, {'a': 0, 'b': 0})
        self.assertEqual(solve(g, prices, buffers=buffers, capacity=7).status, 'INFEASIBLE')

    def test_joint_distinct_storage_spaces(self):
        from .placement import Buffer, verify_joint_placement
        g = Graph((Event('a', 'work', (), ('cpu',), 'test', 'a'),
                   Event('b', 'work', (), ('pi',), 'test', 'b')), complete=True)
        prices = {k: Quantity(3, 'cp0_tick', 'test', 'test') for k in ('a', 'b')}
        buffers = [Buffer('a', 8, 8, 'a', 'a'), Buffer('b', 8, 8, 'b', 'b')]
        spaces = {'a': 'rdram', 'b': 'dmem'}
        capacities = {'rdram': 8, 'dmem': 8}
        result = solve(g, prices, buffers=buffers, capacity=capacities, memory_spaces=spaces)
        self.assertEqual(result.makespan, 3)
        self.assertEqual(result.placement, {'a': 0, 'b': 0})
        self.assertEqual(verify_joint_placement(g, prices, result.witness, buffers, capacities,
                                               result.placement, memory_spaces=spaces), 3)
        with self.assertRaisesRegex(ValueError, 'memory spaces'):
            solve(g, prices, buffers=buffers, capacity={'tmem': 8},
                  memory_spaces={'a': 'tmem', 'b': 'tmem'})
        with self.assertRaisesRegex(ValueError, 'memory spaces'):
            solve(g, prices, buffers=buffers, capacity={'rdram': 8, 'dmem': 4097},
                  memory_spaces=spaces)
        with self.assertRaisesRegex(ValueError, 'invalid address'):
            verify_joint_placement(g, prices, result.witness, buffers,
                                   {'rdram': 8, 'dmem': 7}, result.placement, memory_spaces=spaces)

    def test_joint_priced_real_tile_epilogue_subset(self):
        from dataclasses import replace
        from .g3_recipe import compile_g3_reference
        from .service_catalog import price_graph
        from .placement import Buffer, verify_joint_placement
        from .event_ir import Lease
        graph = compile_g3_reference()
        catalog = price_graph(graph, cache_profile='cold-traced', tile_profile='synthetic-cold')
        names = {f'p00.wg.tile{i}.{op}' for i in range(2) for op in ('invalidate', 'epilogue')}
        # Conditional slice: excluded predecessor work is outside this result.
        events = tuple(replace(e, prerequisites=tuple(p for p in e.prerequisites if p in names))
                       for e in graph.events if e.id in names)
        self.assertEqual(len(events), 4)
        leases = tuple(Lease(f'p00.wg.tile{i}.raw', 0, f'p00.wg.tile{i}.invalidate',
                             f'p00.wg.tile{i}.epilogue') for i in range(2))
        # Restricted accesses still refer to the original raw lease generations.
        subset = Graph(events, leases, complete=True)
        buffers = [Buffer(f'p00.wg.tile{i}.raw@0', 128, 16,
                          f'p00.wg.tile{i}.invalidate', f'p00.wg.tile{i}.epilogue',
                          storage=f'p00.wg.tile{i}.raw') for i in range(2)]
        event_prices = {name: catalog.prices[name] for name in names}
        result = solve(subset, {}, buffers=buffers, capacity=256, event_prices=event_prices)
        baseline = replay(subset, {}, event_prices=event_prices)
        self.assertTrue(result.optimal)
        self.assertEqual(result.makespan, max(s.end for s in baseline))
        self.assertEqual(result.makespan, sum(q.value for q in event_prices.values()))
        self.assertEqual(len(result.placement), 2)
        self.assertEqual(verify_joint_placement(subset, {}, result.witness, buffers, 256,
                                                result.placement, event_prices=event_prices), result.makespan)
        with self.assertRaises(UnpricedService):
            verify_joint_placement(subset, {}, result.witness, buffers, 256,
                                   result.placement, event_prices={})

    def test_interrupts_fail_closed(self):
        graph = Graph((Event('pi', 'transfer', (), ('pi',), 'test', 'pi'),
                       Event('irq', 'isr', ('pi',), ('cpu',), 'test', 'irq', kind='isr', triggered_by='pi', priority=1)), complete=True)
        with self.assertRaisesRegex(ValueError, 'interrupt semantics'):
            solve(graph, {})

    def test_invalid_limit(self):
        with self.assertRaises(ValueError):
            solve(Graph((), complete=True), {}, time_limit_seconds=float('nan'))

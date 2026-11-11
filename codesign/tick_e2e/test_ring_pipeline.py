"""Ring ownership tests; diagnostic fixture ticks are never N64 estimates."""
from dataclasses import replace
import unittest

from .cpsat import compare_candidates, solve
from .event_ir import Event, Graph
from .inventory import Quantity
from .placement import Buffer, reserved_bytes
from .ring_pipeline import RingBlock, RingConfig, build_candidate, descriptor_sizes
from .spec import UnpricedService


def q(ticks):
    return Quantity(ticks, 'cp0_tick', 'DIAGNOSTIC-ASSUMPTION', 'ring test fixture')


def compute_graph():
    events = [Event('start', 'scenario_boundary', (), (), 'test')]
    for i in range(4):
        events.append(Event(f'u{i}', 'consumer', ('start' if i == 0 else f'u{i-1}',),
                            ('rsp',), 'test', f'u{i}'))
    return Graph(tuple(events), complete=True), {f'u{i}': q(7) for i in range(4)}


def costs(operation, block, index, size):
    return q({'issue': 2, 'pi': size, 'finalize': 1,
              'copy': size, 'decode_cpu': size, 'decode_rsp': size}[operation])


def fixture(name='retained', *, slots=2, descriptor=16, resident=(),
            evict=False, transform='direct', wire=16, capacity=256, order='fifo'):
    graph, prices = compute_graph()
    blocks = (tuple(RingBlock(f'b{i}', 'a' if i % 2 == 0 else 'b', 'weights',
                              0, 16, wire, (f'u{i}',), transform=transform)
                    for i in range(4)) if evict else
              (RingBlock('a', 'a', 'weights', 0, 16, wire, ('u0', 'u2'), transform=transform),
               RingBlock('b', 'b', 'weights', 0, 16, wire, ('u1', 'u3'), transform=transform)))
    config = RingConfig((('weights', slots),), descriptor, 4, order=order,
                        resident=resident, alignment=8)
    return build_candidate(name, graph, prices, blocks, config, tensor_bytes={'a': 16, 'b': 16},
                           price=costs, capacity=capacity, work_id='four ordered recurrent reads',
                           resident_ready={tensor: 'start' for tensor in resident})


class RingPipelineTest(unittest.TestCase):
    def test_physical_byte_baselines_are_not_silently_mixed(self):
        from .ring_physical_rows import table, SAMPLED_RDRAM
        reported = {r[0]: r for r in table()}
        normalized = {r[0]: r for r in table(default_relative=True)}
        self.assertEqual(reported['two-slot'][1],
                         SAMPLED_RDRAM['scratch'] - SAMPLED_RDRAM['two-slot'])
        self.assertEqual(normalized['two-slot'][1],
                         SAMPLED_RDRAM['current'] - SAMPLED_RDRAM['two-slot'])
        self.assertEqual(reported['split'], normalized['split'])
        self.assertEqual(reported['two-slot'][2:4], normalized['two-slot'][2:4])
        self.assertLess(normalized['two-slot'][4], reported['two-slot'][4])

    def test_retains_second_visit_and_rejects_overwrite_cycle(self):
        item, stats = fixture()
        self.assertEqual(stats['pi_bytes'], 2 * 16)
        self.assertEqual(stats['ring_array_bytes'], 2 * 16)
        result = solve(item.graph, {}, event_prices=item.event_prices,
                       buffers=item.buffers, capacity=item.capacity,
                       memory_spaces=item.memory_spaces)
        self.assertTrue(result.optimal)
        self.assertEqual(sum(e.operation == 'pi' for e in item.graph.events), 2)
        with self.assertRaisesRegex(ValueError, 'dependency cycle'):
            fixture(slots=1)

    def test_eviction_explicitly_pays_for_second_visit(self):
        retained, a = fixture()
        evicted, b = fixture('evicted', slots=1, evict=True)
        self.assertEqual(b['pi_bytes'], 2 * a['pi_bytes'])
        self.assertEqual(b['ring_array_bytes'], a['ring_array_bytes'] // 2)
        rows = compare_candidates((retained, evicted), baseline_name='retained')
        self.assertEqual(rows[1]['rdram_freed_bytes'], 16)
        self.assertGreater(rows[1]['tick_ms'], rows[0]['tick_ms'])
        self.assertTrue(rows[1]['native_tick_placement_valid'])

    def test_descriptor_chunking_changes_count_not_live_capacity(self):
        whole, a = fixture()
        chunked, b = fixture('chunked', descriptor=8)
        self.assertEqual(a['pi_bytes'], b['pi_bytes'])
        self.assertEqual(a['ring_array_bytes'], b['ring_array_bytes'])
        self.assertEqual(b['pi_descriptors'], 2 * a['pi_descriptors'])
        self.assertEqual(descriptor_sizes(20, 16), (16, 4))
        self.assertEqual(sum(descriptor_sizes(20, 16)), 20)
        with self.assertRaises(ValueError):
            descriptor_sizes(0, 16)
        with self.assertRaisesRegex(ValueError, 'alignment'):
            fixture(descriptor=9)

    def test_residency_counts_whole_tensor_and_requires_ready_evidence(self):
        item, stats = fixture('resident-a', resident=('a',))
        self.assertEqual(stats['pi_bytes'], 16)
        self.assertEqual(stats['resident_tensor_bytes'], 16)
        self.assertEqual(reserved_bytes(item.buffers, memory_spaces=item.memory_spaces)['rdram'],
                         stats['resident_tensor_bytes'] + stats['ring_array_bytes'])
        graph, prices = compute_graph()
        block = RingBlock('a', 'a', 'weights', 0, 16, 16, ('u0',))
        config = RingConfig((('weights', 1),), 16, 1, resident=('a',))
        with self.assertRaisesRegex(ValueError, 'explicit ready'):
            build_candidate('bad', graph, prices, (block,), config, tensor_bytes={'a': 16},
                            price=costs, capacity=64, work_id='fixture')

    def test_compression_and_copy_charge_staging_and_transform(self):
        compressed, stats = fixture('compressed', transform='decode_cpu', wire=8)
        self.assertEqual(stats['pi_bytes'], 2 * 8)
        self.assertEqual(stats['encoded_staging_bytes'], 2 * 8)
        self.assertEqual(stats['transform_read_write_bytes'], 2 * (8 + 16))
        self.assertEqual(sum(e.operation == 'decode_cpu' for e in compressed.graph.events), 2)
        self.assertEqual(reserved_bytes(compressed.buffers)['rdram'],
                         stats['ring_array_bytes'] + stats['encoded_staging_bytes'])
        copied, stats = fixture('copy', transform='copy')
        self.assertEqual(stats['encoded_staging_bytes'], stats['ring_array_bytes'])
        self.assertEqual(stats['transform_read_write_bytes'], 2 * 2 * 16)
        with self.assertRaisesRegex(ValueError, 'invalid block'):
            fixture(wire=8)
        # RSP decode needs explicit SP/DMEM kernels, not a bare RSP price.
        with self.assertRaisesRegex(ValueError, 'invalid block'):
            fixture(transform='decode_rsp', wire=8)

    def test_budget_reserves_distinct_arrays_even_when_trace_is_short(self):
        item, stats = fixture(slots=4, capacity=32)
        self.assertEqual(stats['ring_array_bytes'], 4 * 16)
        result = solve(item.graph, {}, event_prices=item.event_prices,
                       buffers=item.buffers, capacity=item.capacity,
                       memory_spaces=item.memory_spaces)
        self.assertEqual(result.status, 'INFEASIBLE')

    def test_explicit_pi_order_never_issues_a_second_pending_command(self):
        graph, prices = compute_graph()
        blocks = (RingBlock('a', 'a', 'weights', 0, 16, 16, ('u0', 'u2')),
                  RingBlock('b', 'b', 'weights', 0, 16, 16, ('u1', 'u3')))
        config = RingConfig((('weights', 2),), 16, 4, order='explicit',
                            issue_sequence=('b', 'a'))
        item, _ = build_candidate('reverse', graph, prices, blocks, config,
                                  tensor_bytes={'a': 16, 'b': 16}, price=costs,
                                  capacity=64, work_id='four ordered recurrent reads')
        result = solve(item.graph, {}, event_prices=item.event_prices,
                       buffers=item.buffers, capacity=item.capacity,
                       memory_spaces=item.memory_spaces)
        self.assertGreaterEqual(result.witness['ring.a.issue0'].start,
                                result.witness['ring.b.pi0'].end)
        with self.assertRaisesRegex(ValueError, 'every streamed block'):
            build_candidate('invalid', graph, prices, blocks,
                            replace(config, issue_sequence=('a',)),
                            tensor_bytes={'a': 16, 'b': 16}, price=costs,
                            capacity=64, work_id='fixture')

    def test_missing_price_and_compute_omissions_are_preserved(self):
        graph, prices = compute_graph()
        block = RingBlock('a', 'a', 'weights', 0, 16, 16, ('u0',))
        config = RingConfig((('weights', 1),), 16, 1)
        args = dict(tensor_bytes={'a': 16}, capacity=64, work_id='fixture')
        with self.assertRaises(UnpricedService):
            build_candidate('missing', graph, prices, (block,), config,
                            price=lambda *args: None, **args)
        partial = replace(graph, complete=False, omissions=('unpriced attention',))
        item, _ = build_candidate('partial', partial, prices, (block,), config, price=costs, **args)
        self.assertFalse(item.graph.complete)
        self.assertEqual(item.graph.omissions, partial.omissions)

    def test_permanent_ring_cannot_hide_behind_earlier_scratch(self):
        graph = Graph((Event('prep', 'prep', (), ('cpu',), 'test', 'prep'),
                       Event('use', 'consumer', ('prep',), ('rsp',), 'test', 'use')),
                      complete=True)
        block = RingBlock('a', 'a', 'weights', 0, 16, 16, ('use',), ('prep',))
        item, _ = build_candidate('lifetime', graph, {'prep': q(5), 'use': q(5)},
                                  (block,), RingConfig((('weights', 1),), 16, 1),
                                  tensor_bytes={'a': 16}, price=costs, capacity=16,
                                  work_id='prep then consumer',
                                  base_buffers=(Buffer('scratch', 16, 16, 'prep', 'prep'),))
        result = solve(item.graph, {}, event_prices=item.event_prices,
                       buffers=item.buffers, capacity=item.capacity,
                       memory_spaces=item.memory_spaces)
        self.assertEqual(result.status, 'INFEASIBLE')

    def test_resident_address_still_waits_for_route(self):
        graph, prices = compute_graph()
        block = RingBlock('a', 'a', 'weights', 0, 16, 16, ('u2',), ('u1',))
        config = RingConfig((('weights', 1),), 16, 1, resident=('a',))
        item, _ = build_candidate('route', graph, prices, (block,), config,
                                  tensor_bytes={'a': 16}, price=costs, capacity=64,
                                  work_id='route before resident use', resident_ready={'a': 'start'})
        ready = next(e for e in item.graph.events if e.id == 'ring.a.ready')
        self.assertIn('u1', ready.prerequisites)

    def test_route_and_ready_groups_gate_only_declared_consumers(self):
        graph, prices = compute_graph()
        blocks = (RingBlock('a', 'a', 'shared', 0, 16, 16, ('u0', 'u2')),
                  RingBlock('b', 'b', 'expert', 0, 16, 16, ('u1', 'u3'),
                            ready_after=('start',)))
        config = RingConfig((('shared', 1), ('expert', 1)), 16, 2,
                            ready_groups=(('a', 'b'),), retire_groups=(('a', 'b'),))
        item, _ = build_candidate('coupled', graph, prices, blocks, config,
                                  tensor_bytes={'a': 16, 'b': 16}, price=costs,
                                  capacity=64, work_id='fixture')
        by_id = {e.id: e for e in item.graph.events}
        self.assertIn('ring.b.ready', by_id['u0'].prerequisites)
        self.assertIn('u3', by_id['ring.a.release'].prerequisites)
        self.assertNotIn('start', by_id['ring.a.acquire'].prerequisites)
        self.assertIn('start', by_id['ring.b.acquire'].prerequisites)
        self.assertIn('u0', by_id['u1'].prerequisites)
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            build_candidate('overlap', graph, prices, blocks,
                            replace(config, retire_groups=(('a', 'b'), ('b',))),
                            tensor_bytes={'a': 16, 'b': 16}, price=costs,
                            capacity=64, work_id='fixture')


if __name__ == '__main__':
    unittest.main()

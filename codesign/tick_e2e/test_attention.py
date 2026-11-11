import unittest
from dataclasses import replace

from .event_ir import Graph

from .g3_recipe import compile_g3_reference


class AttentionTest(unittest.TestCase):
    def test_pipeline_order_and_key_lifetimes(self):
        graph = compile_g3_reference()
        events = {e.id: e for e in graph.events}
        p = 'p00.attention.'
        self.assertIn(p + 'key0.unpack', events[p + 'key2.submit'].prerequisites)
        self.assertIn(p + 'key2.syncpoint', events[p + 'softmax0'].prerequisites)
        self.assertIn(p + 'weights0.writeback', events[p + 'value0.submit'].prerequisites)
        self.assertIn(p + 'value7.execute', events[p + 'value.wait'].prerequisites)
        self.assertIn(p + 'value0.unpack_second', events[p + 'value0.reduce'].prerequisites)
        self.assertEqual(8, sum(l.region.startswith(p + 'key') for l in graph.leases))

    def test_cache_maintenance_touches_all_value_buffers(self):
        graph = compile_g3_reference()
        events = {e.id: e for e in graph.events}
        p = 'p00.attention.'
        for h in range(8):
            self.assertEqual(512, events[p + f'weights{h}.writeback'].size.value)
            for half in ('first', 'second'):
                self.assertIn(p + f'value{h}.{half}@0', events[p + f'value.{half}_invalidate'].reads)
        for half in ('first', 'second'):
            self.assertEqual(2048, events[p + f'value.{half}_invalidate'].size.value)
        leases = tuple(replace(l, release=p + 'value.wait')
                       if l.region == p + 'value0.first' else l for l in graph.leases)
        with self.assertRaisesRegex(ValueError, 'access outside lease lifetime'):
            Graph(graph.events, leases, omissions=graph.omissions)

    def test_halves_and_buffer_lifetimes_are_enforced(self):
        graph = compile_g3_reference()
        events = {e.id: e for e in graph.events}
        p = 'p00.attention.'
        self.assertIn(p + 'key0.half0', events[p + 'key0.execute'].prerequisites)
        self.assertIn(p + 'value0.half0', events[p + 'value0.execute'].prerequisites)
        self.assertIn(p + 'weights0@0', events[p + 'value0.execute'].reads)
        self.assertIn(p + 'value0.second@0', events[p + 'value0.unpack_second'].reads)
        leases = tuple(replace(l, release=p + 'value0.half0')
                       if l.region == p + 'weights0' else l for l in graph.leases)
        with self.assertRaisesRegex(ValueError, 'access outside lease lifetime'):
            Graph(graph.events, leases, omissions=graph.omissions)


if __name__ == '__main__':
    unittest.main()

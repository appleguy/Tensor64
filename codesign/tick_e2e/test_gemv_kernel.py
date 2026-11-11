import unittest
from dataclasses import replace

from codesign.tick_e2e.event_ir import Graph
from codesign.tick_e2e.gemv_kernel import gemv


class GemvKernelTest(unittest.TestCase):
    def test_cache_and_raw_order(self):
        graph = gemv('q', 512, 512)
        events = {e.id: e for e in graph.events}
        self.assertIn('q.input', events['q.activation_writeback'].prerequisites)
        self.assertIn('q.execute', events['q.invalidate'].prerequisites)
        self.assertIn('q.invalidate', events['q.unpack'].prerequisites)
        self.assertIn('q.unpack', events['q.convert'].prerequisites)
        self.assertEqual(events['q.execute'].size.value, 2048)
        self.assertEqual([events['q.' + x].size.value for x in
                          ('activation_writeback', 'sums_writeback', 'invalidate', 'unpack')],
                         [1024, 32, 2048, 2048])
        self.assertFalse(graph.complete)
        self.assertNotIn('q.convert', {e.id for e in gemv('q', 512, 512, convert=False).events})

    def test_validation_and_raw_lifetime(self):
        for rows, cols in ((0, 64), (16385, 64), (32, 32), (True, 64)):
            with self.assertRaises(ValueError):
                gemv('q', rows, cols)
        graph = gemv('q', 32, 64)
        events = list(graph.events)
        i = next(i for i, e in enumerate(events) if e.id == 'q.convert')
        events[i] = replace(events[i], reads=('q.raw@0',))
        with self.assertRaisesRegex(ValueError, 'outside lease lifetime'):
            Graph(tuple(events), graph.leases)


if __name__ == '__main__':
    unittest.main()

import unittest
from dataclasses import replace

from codesign.tick_e2e.event_ir import Graph
from codesign.tick_e2e.tile_kernel import tiled_gemv


class TileKernelTest(unittest.TestCase):
    def test_fences_and_numerical_order(self):
        graph = tiled_gemv('g', 64, 64)
        e = {x.id: x for x in graph.events}
        self.assertEqual(e['g.tile0.dma'].size.value, 128)
        self.assertIn('g.tile0.dma', e['g.tile0.counter'].prerequisites)
        self.assertIn('g.tile0.counter', e['g.tile0.invalidate'].prerequisites)
        self.assertIn('g.tile0.epilogue', e['g.tile1.epilogue'].prerequisites)
        self.assertIn('g.rsp_done', e['g.complete'].prerequisites)
        self.assertIn('g.tile1.epilogue', e['g.complete'].prerequisites)
        self.assertFalse(graph.complete)
        self.assertEqual(graph, tiled_gemv('g', 64, 64))

    def test_lifetimes_and_geometry(self):
        graph = tiled_gemv('g', 64, 64)
        events = list(graph.events)
        i = next(i for i, e in enumerate(events) if e.id == 'g.tile1.epilogue')
        events[i] = replace(events[i], reads=('g.tile0.raw@0',))
        with self.assertRaisesRegex(ValueError, 'outside lease lifetime'):
            Graph(tuple(events), graph.leases)
        for rows, cols in ((0, 64), (32, 33), (33, 64), (True, 64)):
            with self.assertRaises(ValueError):
                tiled_gemv('g', rows, cols)


if __name__ == '__main__':
    unittest.main()

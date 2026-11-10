import unittest

from .sp_gemv import expand
from .spec import UnpricedService


class SpGemvTest(unittest.TestCase):
    def test_cached_transfer_geometry(self):
        g = expand('k', 64, 512)
        by = {}
        for e in g.events:
            by.setdefault(e.operation, []).append(e)
        self.assertEqual([32], [e.size.value for e in by['sp_input_dma_sums']])
        self.assertEqual([1024], [e.size.value for e in by['sp_input_dma_activation']])
        self.assertEqual(16, len(by['sp_input_dma_weight']))
        self.assertEqual([64, 64], [e.size.value for e in by['sp_input_dma_scales_2d']])
        self.assertEqual(2, len(by['sp_output_dma']))
        self.assertFalse(g.complete)
        events = {e.id: e for e in g.events}
        self.assertEqual(('k.chunk0.weight1',), events['k.chunk0.compute0'].prerequisites)
        self.assertEqual(('k.chunk0.output',), events['k.chunk1.weight0'].prerequisites)
        with self.assertRaises(UnpricedService):
            g.bind_services({})

    def test_wide_refetch_and_bad_geometry(self):
        g = expand('wide', 32, 576)
        self.assertEqual(9, sum(e.operation == 'sp_input_dma_activation' for e in g.events))
        self.assertEqual(9, sum(e.operation == 'sp_input_dma_weight' for e in g.events))
        for rows, cols in ((0, 64), (33, 64), (32, 65), (16416, 64)):
            with self.assertRaises(ValueError):
                expand('bad', rows, cols)


if __name__ == '__main__':
    unittest.main()

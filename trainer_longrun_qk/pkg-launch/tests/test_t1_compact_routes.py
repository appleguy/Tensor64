"""Test prefill, shrinking decode batches and stop accounting."""
import unittest
import torch
from experiments.t1_compact_routes import Routes


class TestRoutes(unittest.TestCase):
    def test_stops_drift_and_batch_shrink(self):
        observer = Routes({'a':[1,2], 'b':[3,4]})
        for n in (4,3):
            for i in range(12):
                selected = torch.arange(4).repeat(n, 1)
                if i == 3 and n == 3:
                    selected[0, 1] = 6
                    selected[2, 0] = 8
                observer.hook(i)(None, (None, selected))
            if n == 4:
                observer.collect([[1,2], [3,4]], [1,5])
            else:
                observer.collect([[3,4,5]], [6])
        result = observer.finish([dict(id='a', prompt_ids=[1,2], ids=[1]),
                                  dict(id='b', prompt_ids=[3,4], ids=[5,6])])
        self.assertEqual(result['route_revisions'], {'a':[0], 'b':[0,1]})
        self.assertEqual(len(result['routes']['a']), 2)
        self.assertEqual(len(result['routes']['b']), 3)
        self.assertEqual(result['routes']['b'][0][3], [0,1,2,3])
        self.assertEqual(result['routes']['b'][2][3], [8,1,2,3])

    def test_missing_layers(self):
        with self.assertRaises(ValueError):
            Routes({'a':[2]}).collect([[2]], [3])


if __name__ == '__main__':
    unittest.main()

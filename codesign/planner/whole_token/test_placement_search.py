import unittest

from placement_search import search


class PlacementSearchTest(unittest.TestCase):
    def test_keeps_any_replayed_gain_and_rejects_infeasible_layout(self):
        seen = []
        def neighbors(current):
            initial = current()
            yield [initial+1, initial+2, initial+3]
        def replay(layout, route):
            seen.append(route)
            if layout == 1:
                return None
            return 100 - layout/1000, layout
        best, mean, attempts, improvements = search(0, neighbors, replay, [1, 2])
        self.assertEqual((best, attempts, seen), (3, 3, [1, 2, 1, 1, 2, 1, 2]))
        self.assertEqual(len(improvements), 2)
        self.assertAlmostEqual(mean[0], 99.997)

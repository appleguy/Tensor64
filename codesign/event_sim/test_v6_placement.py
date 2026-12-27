import unittest
from collections import Counter

from .v6_placement import PI_PAGE_BYTES, combine, encode, layer_frontier, pack


class Placement(unittest.TestCase):
    def test_same_hit_count_different_rank_and_order(self):
        groups = Counter({(3, 2, 1, 0): 5, (0, 1, 2, 3): 1})
        prices = [1000 - 10 * (code % 3) - (code // 27) for code in range(81)]
        path = list(layer_frontier(groups, prices, 2))
        self.assertEqual(path[1][1][3], 1)
        self.assertEqual(path[2][1][3], 2)
        for count, (cost, pins) in enumerate(path):
            self.assertEqual(sum(pins), count)
            self.assertEqual(cost, sum(n * prices[encode(pins, keys)]
                                       for keys, n in groups.items()))

    def test_split_pool_rejects_infeasible_all_pairs(self):
        path = [(10, (0, 0)), (9, (1, 0)), (5, (2, 0)), (4, (2, 1))]
        plan = combine([path, path], budget=4, pair_slots=1)
        self.assertEqual(sorted(map(sum, plan)), [1, 3])
        pages = [i * PI_PAGE_BYTES for i in (1, 3, 4, 5)]
        extent = pack(plan, pages)
        self.assertEqual(sorted(a + i * PI_PAGE_BYTES for _, _, n, a in extent
                                for i in range(n)), pages)

"""Ring equivalence and byte ownership in the v6 K144 release search."""
from collections import Counter
import unittest

from . import v6_release_search as r
from .test_v6_search_adapter import model
from .v6_prefix_depth import BUNDLE, K144, Price


class ReleaseSearchTest(unittest.TestCase):
    def setUp(self):
        self.donor = model().services["resident1"]

    def test_half_open_wrap_vs_physical_ring(self):
        depths = (0, 1, 4, 2)
        for cuts in ((2, 5, 3), r.CONTROL, (9, 9, 9)):
            phases = r.splits(depths, cuts)
            self.assertEqual(len(phases), 64)
            for p, split in enumerate(phases):
                actual = []
                cursor = p
                for j, n in enumerate(r.posts(depths, cuts)):
                    ids = [(cursor+i)%64 for i in range(n)]
                    if ids[-1] < ids[0]:
                        actual.append(j)
                    cursor += n
                self.assertEqual(cursor-p, 40-sum(depths))
                self.assertEqual(actual, [] if split == -1 else [split])

    def test_joined_ack_protects_each_successor(self):
        depths = (4, 3, 1, 0)
        for cuts in ((4, 2, 1), (9, 9, 9), (8, 4, 5)):
            schedule = r.simulate(self.donor, depths, cuts=cuts, detail=True)
            posts = [e for e in schedule["events"] if e["kind"] == "post"]
            self.assertEqual([e["jobs"] for e in posts], list(r.posts(depths, cuts)))
            for i, (cut, depth) in enumerate(zip(cuts, depths[1:])):
                first, tail = posts[1+2*i:3+2*i]
                self.assertEqual(first["sector"], depth*256)
                self.assertEqual(first["end"], sum(K144[:cut]))
                self.assertGreaterEqual(first["ack"], first["end"])
                self.assertEqual(tail["sector"], first["end"])
                self.assertEqual(tail["ack"], BUNDLE)
                self.assertEqual(tail["end"], BUNDLE)
            self.assertEqual(len([e for e in schedule["events"] if e["kind"]=="pi"]), 148)
        for bad in ((3, 6, 6), (4, 1, 6), (6, 6, 10), (6, 6)):
            with self.assertRaises(ValueError):
                r.simulate(self.donor, depths, cuts=bad)

    def test_control_and_selected_prices(self):
        s = self.donor
        d = (4, 4, 4, 4)
        weights = Counter({0: 5, 58: 2, 60: 3})
        x = r.solve((d, weights, [s], "all", 200))
        price = Price(s)
        self.assertEqual(x["baseline"][0],
                         sum(w*price(d, p)[0]["ticks"] for p, w in weights.items()))
        self.assertGreaterEqual(x["phase_gain"][0], x["gain"][0])
        self.assertGreaterEqual(x["gain"][0], 0)
        self.assertEqual(sum(r.adjusted(s, (7, 5, 9), 200).post), sum(s.post))
        self.assertEqual(x["common"][666], (0,))
        screen = dict(records=[x], mode="all", metrics=dict(rate=200, common_best=666,
                      common_gain_resident1=0, gain_resident1=x["gain"][0]*r.MS/535,
                      phase_gain_resident1=x["phase_gain"][0]*r.MS/535))
        self.assertEqual(r.transfer(screen, {d: weights}, [s], 200)["phase"]["observations"], 10)
        with self.assertRaises(ValueError):
            r.transfer(screen, {d: Counter({0:1})}, [s], 0)

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.11.8

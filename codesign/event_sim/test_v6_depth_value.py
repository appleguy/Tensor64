import unittest

from .test_v6_search_adapter import model
from .v6_depth_value import (BLOCKS, PATTERNS, Prompt, group, mixed, observed_blocks,
                             simulate, MS, LAYERS)


class DepthTests(unittest.TestCase):
    def test_decisions_are_after_first_read(self):
        rows = []
        for policy in BLOCKS:
            n = 8
            clean = 0
            for j,mode in enumerate(PATTERNS):
                adapt = policy=="ready4"
                count = 7 if adapt and j<4 else 8
                progress = j if adapt and 0<j<4 else 0
                rows.append(dict(pattern=mode, policy=policy,issued=n,clean=clean,
                                 ready=7 if j==0 else n,next_n=count,next_clean=progress))
                n,clean = count,progress
        self.assertEqual(len(observed_blocks(dict(cases=rows))),4)
        rows[8]["ready"] = 8
        with self.assertRaisesRegex(ValueError,"transition"):
            observed_blocks(dict(cases=rows))

    def test_against_exact_ring_and_host_delta(self):
        m = model(wrap_cost=900)
        p = Prompt(m,0,"resident1",[0,0])
        counts = ((7,6,8)*4,(8,7,7)*4)
        expected = p.run(counts)
        w = [(n,p.normal["body"][i][8],p.normal["body"][i][n],42)
             for row in counts for i,n in enumerate(row)]
        scored = p.price(counts,w)
        self.assertEqual([r["alternative"] for r in scored[0]],
                         [t+42*LAYERS for t in expected["ticks"]])
        self.assertEqual(group([scored])["skipped8"],16)
        self.assertEqual(group([scored])["skipped_more"],4)
        self.assertEqual(scored[1],expected["wraps"]-p.base["wraps"])

    def test_tighter_horizon_does_not_move_router_or_change_pi(self):
        m = model()
        p = Prompt(m,0,"resident1",[0,0])
        base = p.normal["attention"]
        samples = {7:list(range(100,800,100)),8:list(range(100,800,100))+[2000]}
        prices = mixed(base,m.services["resident1"],samples,1000)
        self.assertEqual(prices["windows"][0][8]["ready"],7)
        self.assertEqual(prices["windows"][0][8]["first"],base[0]["count"])
        self.assertEqual(prices["windows"][0][7]["ready"],7)
        normal = mixed(base,m.services["resident1"],samples)
        row = simulate([p],[normal],[[0]*24],50)
        self.assertEqual(row["skipped8"],0)
        self.assertAlmostEqual(row["net_ms"],-50*LAYERS*MS)
        with self.assertRaisesRegex(ValueError,"unmeasured"):
            mixed(base,m.services["resident1"],samples,100)

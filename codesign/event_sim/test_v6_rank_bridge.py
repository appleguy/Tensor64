"""Crossing a rank is optional. The same occupancy and HEAD rules apply."""
from dataclasses import replace
import unittest

from .test_v6_event_cost import synthetic_clock, model
from .v6_event_trial import FEATURES, partition, task
from .v6_pi_lookahead import RankBridge, simulate


class RankBridgeTest(unittest.TestCase):
    def setUp(self):
        self.s = model().services["resident1"]
        self.t = synthetic_clock()

    def replay(self, depths, bridge=None, **kwargs):
        return simulate(self.s, timing=self.t, bridge=bridge, detail=True,
                        **task(depths, 14, "range"), **kwargs)

    def test_empty_mask_cost_and_historical_reproduction(self):
        d = (3,2,2,2)
        control = self.replay(d)
        disabled = self.replay(d, RankBridge(mask=0,branch=0))
        self.assertNotIn("rank", control["stats"])
        self.assertEqual(disabled["timeline"], control["timeline"])
        self.assertEqual(disabled["pi"], control["pi"])
        self.assertEqual(disabled["stats"]["boundary_tests"], 3)

    def test_terminal_uses_slowed_work_and_joins_before_read_and_tail(self):
        d = (3,2,2,2)
        bridge = RankBridge()
        r = self.replay(d, bridge)
        self.assertEqual(r, self.replay(d,bridge,fast_idle=True))
        self.assertEqual(r["ticks"],sum(r["stats"].get(k,0) for k in FEATURES))
        self.assertEqual(r["ticks"],partition(r["timeline"])["total"])
        first = [p for p in r["pi"] if p["overlap"] == "rank"]
        self.assertEqual([p["band"] for p in first],[28,56,84])
        for p in first:
            self.assertEqual((p["ack"],p["slot"],p["need"],p["size"]),(102,0,0,52224))
            self.assertEqual(p["joined"]-p["issue"],bridge.lead+61100+bridge.extra_work+bridge.join)
            for lo,hi in [(a,b) for a,b,_ in r["reads"]] + [s[-2:] for s in r["posts"]]:
                self.assertTrue(hi<=p["issue"] or lo>=p["joined"])

    def test_cold_source_at_threshold_and_one_short(self):
        d = (0,0,0,0)
        self.t = replace(self.t,consume=(43000,)*112)
        self.s = replace(self.s,dat=tuple(4*v for v in self.s.dat))
        r = self.replay(d, RankBridge())
        self.assertEqual(r["stats"]["bridge_blocked"],3)
        self.assertFalse(any(p["overlap"]=="rank" for p in r["pi"]))
        self.assertTrue(all(p["head"] >= p["need"] for p in r["pi"]))
        self.assertEqual(r,self.replay(d,RankBridge(),fast_idle=True))

    def test_mask_and_wire_bound(self):
        self.t = replace(self.t,consume=(43000,)*112)
        bridge = RankBridge(mask=2)
        r = self.replay((4,4,4,4),bridge)
        first = [p for p in r["pi"] if p["overlap"] == "rank"]
        self.assertEqual([p["band"] for p in first],[56])
        p = first[0]
        self.assertEqual(p["joined"]-p["issue"],bridge.to_len+47900+bridge.join)
        self.assertEqual(r["stats"]["warm_bridge"],1)

    def test_malformed(self):
        for options in (dict(mask=8),dict(branch=-1),dict(lead=10),dict(join=1.5)):
            with self.assertRaises(ValueError):
                RankBridge(**options)
        with self.assertRaisesRegex(ValueError,"measured"):
            simulate(self.s,**task((0,0,0,0),7,"range"),bridge=RankBridge())

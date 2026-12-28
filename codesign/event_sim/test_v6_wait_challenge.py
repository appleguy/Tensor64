"""Synthetic checks of causal wait policies and physical placement."""
import unittest

from . import v6_wait_challenge as w
from .test_v6_event_cost import synthetic_clock
from .test_v6_search_adapter import model
from .v6_schedule import TICK_HZ


class WaitChallenge(unittest.TestCase):
    def setUp(self):
        self.service = model().services["resident1"]
        self.clock = synthetic_clock()
        first = (w.LANDING-w.SCRATCH)//w.PI_PAGE_BYTES
        self.hot = [(first+j,first+j+1) for j in (0,2,4)] + [()]
        self.d = (2,2,2,0)
        self.p = w.trial.place(self.d, self.d, 10, guard="range", hot=self.hot)
        self.layer = dict(layer=0, first_demand=63, tail=63+34, mask=9,
                          demand_start=10000, keys=[0,1,2,3])

    def simulate(self, change):
        return w.replay(self.layer, self.p, self.clock, self.service, change)

    def test_first_probe_preserves_control_overhead_and_retries(self):
        host = w.Host(self.clock, w.Change(quick=True), False)
        self.assertEqual(host.gap("idle","idle"), self.clock.gap("idle","idle"))
        self.assertEqual(self.clock.gap("gate","idle")-host.gap("gate","idle"),
                         w.IDLE_COUNT-w.IDLE_COUNT//4)
        self.assertEqual(host.read, self.clock.read)

    def test_earlier_prefix_waits_for_live_readers_and_splits_seam(self):
        place, pi = w.landed(self.p)
        first, tail = place.releases[5:]
        self.assertEqual(first.head, self.p.releases[5].head)
        self.assertEqual(first.claims[0].address, w.LANDING)
        self.assertEqual(tail.claims[0].address, w.SCRATCH+w.CUT*512)
        self.assertEqual(first.fence, ((0,512*512),(1,512*512),(2,400*512)))
        need, pieces = pi.rows[3*w.BANDS+13]
        self.assertEqual(need, 31)
        self.assertEqual([p[1] for p in pieces], [50176,2048])
        self.assertEqual(pieces[0][0]+pieces[0][1], w.LANDING+w.CUT*512)
        self.assertEqual(pieces[1][0], tail.claims[0].address)
        self.assertEqual(pieces[1][2], pieces[0][1])
        with self.assertRaises(ValueError):
            w.landed(w.trial.place((1,)*4, (1,)*4, 10, guard="range"))

    def test_replay_preserves_bytes_head_and_priced_lookup(self):
        baseline = self.simulate(w.Change())
        self.layer["demand_count"] = baseline["ticks"]
        frozen = dict(wall=baseline["ticks"]+w.LOOKUP, layers=[self.layer])
        base = w.describe(frozen,[baseline])
        for name, policy in w.MENU.items():
            with self.subTest(arm=name):
                r = self.simulate(policy)
                self.assertEqual(len(r["pi"]), len(baseline["pi"])+int(policy.land))
                self.assertEqual(len(r["raw"]), 34)
                self.assertEqual(r["terms"]["lookup"], w.LOOKUP)
                self.assertEqual(sum(r["terms"].values()), r["ticks"]+w.LOOKUP*(not policy.defer))
                self.assertTrue(all(p["head"] >= p["need"] for p in r["pi"]))
                self.assertTrue(all(a["joined"] <= b["issue"] for a,b in w.pairwise(r["pi"])))
                result = w.compare(base, w.describe(frozen,[r]), [baseline], [r])
                self.assertAlmostEqual(result["token_ms"], result["token_count"]*1000/TICK_HZ)
                self.assertEqual(result["waits"]["wait"], r["terms"]["idle_wait"])
                self.assertEqual(result["counts"]["carried"], base[0]["counts"]["carried"]
                                 +result["counts"]["rank_carries"]
                                 +result["ordinary_carries_won"]-result["ordinary_carries_lost"])

    def test_missed_publication_cannot_borrow_an_unreached_page(self):
        # C still owns the fourth and fifth landing slots. Look for the
        # real contiguous ACK, including joined out-of-order PI pieces.
        r = self.simulate(w.Change(land=True))
        before = r["posts"][5][-2]
        self.assertTrue(any(p["band"]//w.BANDS == 2 and p["ack"] >= 400*512
                            and p["joined"] <= before for p in r["pi"]))


if __name__ == "__main__":
    unittest.main()


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.34

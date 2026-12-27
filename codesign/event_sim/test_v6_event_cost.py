"""Operation prices, data separation, timing and causality on synthetic inputs."""
from dataclasses import replace
import unittest

from .test_v6_search_adapter import model
from .v6_event_cost import Clock, fit, observations, slope
from .v6_event_trial import FEATURES, anchor, choose, hold, partition, task
from .v6_pi_lookahead import Policy, simulate
from .v6_schedule import BANDS, TOP, IDLE_COUNT


def synthetic_clock():
    gaps = dict.fromkeys(("post", "carry", "consume", "read_consume", "read_pi",
                          "read_join", "gate", "sync", "end"), 13)
    gaps.update({"idle": IDLE_COUNT+385, ("idle","idle"): IDLE_COUNT+512,
                 ("post","idle"): IDLE_COUNT+850, ("read_join","post"): 125})
    return Clock(gaps, dict(join=193, consume=192, pi=189, idle=161),
                 {52224: 47900}, {(None,k): 1200 for k in range(7)},
                 (61100,)*(BANDS*TOP), (72000,)*TOP, {"all": (73,109,62400,45)}, ("x",))


class EventCostTest(unittest.TestCase):
    def setUp(self):
        self.s = model().services["resident1"]
        self.timing = synthetic_clock()

    def test_centered_size_recovers_within_band_coefficient(self):
        # More traffic goes to the naturally slower bands. Fitting across
        # bands without the fixed effect would overprice concurrent bytes.
        def sizes(i):
            return (0, 512*(i+1), 1024*(i+1)) if i%3 else (512,)
        t = {i: [(n, 32000+100*i+n/32) for n in sizes(i)] for i in range(BANDS*TOP)}
        beta, base = slope(t)
        self.assertAlmostEqual(beta, 1/32)
        for i, v in enumerate(base):
            self.assertAlmostEqual(v, 32000+100*i)
        with self.assertRaisesRegex(ValueError, "no variation"):
            slope({i: [v[0]] for i,v in t.items()})
        del t[4]
        with self.assertRaisesRegex(ValueError, "missing"):
            slope(t)

    def test_transfer_reconciles_every_tick_and_branch(self):
        for d in ((4,3,0,0), (3,2,0,0), (3,3,0,0), (0,0,0,0), (4,4,4,4)):
            for guard in (True, "range"):
                spec = task(d, 15, guard, split=4)
                service = replace(self.s, dat=tuple(v*5 if i%9 == 0 else v
                                                    for i,v in enumerate(self.s.dat)))
                def run(**opts):
                    return simulate(service, timing=self.timing, **spec, **opts)
                r = run(detail=True, fast_idle=False)
                self.assertEqual(r, run(detail=True, fast_idle=True))
                self.assertEqual(run(), {k:r[k] for k in ("ticks","jobs","peak","stats")})
                self.assertGreater(r["stats"]["idle"], 0)
                self.assertEqual(r["stats"]["polls"], len(r["reads"]))
                self.assertEqual(r["ticks"], sum(r["stats"][k] for k in FEATURES))
                self.assertEqual(r["ticks"], sum(gap+n for _,_,gap,n in r["timeline"]))
                for k,v in partition(r["timeline"])["spent"].items():
                    self.assertEqual(v,r["stats"][k])
                self.assertEqual(r["stats"]["publish"], 1200*7+350)
                self.assertEqual(r["stats"]["work"], sum(
                    k[4] if kind=="carry" else n if kind=="consume" else 0
                    for kind,k,_,n in r["timeline"]))
                self.assertTrue(all(p["joined"] >= p["finish"] for p in r["pi"]))

    def test_high_join_leaves_hole_and_later_closes_it(self):
        r = simulate(self.s, **task((4,3,0,0),15,"range"), timing=self.timing, detail=True)
        high = 0
        for prev,p,nxt in zip(r["pi"], r["pi"][1:], r["pi"][2:]):
            if p["overlap"]=="high":
                high += 1
                self.assertEqual(p["ack"], prev["ack"])
                self.assertEqual((nxt["part"],nxt["band"]), (0,p["band"]))
                self.assertEqual((nxt["ack"]-p["ack"])*512, p["size"]+nxt["size"])
        self.assertGreater(high,0)

    def test_refit_synthetic_events_and_never_double_price(self):
        controls = []
        for i,mask in enumerate((0,15)):
            out = simulate(self.s, **task((3,2,0,0), mask, "range"),
                           timing=self.timing, detail=True)
            controls.append(dict(case=str(i),rows=out["timeline"]))
        timing = fit(controls)
        self.assertEqual(timing.gap("idle","idle"), IDLE_COUNT+512)
        self.assertEqual(timing.post(0,7), 1200)
        self.assertEqual(timing.read["idle"],161)
        self.assertEqual(timing.carry(0,52224)[2],62400)
        for opts in (dict(idle_poll=250), dict(idle_extra=5)):
            with self.assertRaisesRegex(ValueError, "extra fees"):
                simulate(self.s,(0,)*4,Policy(),timing=timing,**opts)
        for policy in (Policy(test=128), Policy(rank=True), Policy(gate=True),
                       Policy(checkpoint=512)):
            with self.assertRaisesRegex(ValueError, "two-slot"):
                simulate(self.s,(0,)*4,policy,timing=timing)

    def test_lossless_partition(self):
        n = TOP*BANDS
        c = dict(case="test", landed_pages=[0]*4, transfers=[], publications=[],
                 poll_spans=[], gate_spans=[], unmarked_count=n, total_count=5*n,
                 consumer_count=4*n, exposed_pi_count=0,
                 consumer_spans=[dict(start=5*i+1,end=5*i+5,count=4) for i in range(n)])
        self.assertEqual(len(observations(c)["rows"]), n+1)
        c["unmarked_count"] += 1
        with self.assertRaisesRegex(ValueError, "close"):
            observations(c)
        c["poll_spans"].append(dict(reason="idle",lo=3,hi=5))
        with self.assertRaisesRegex(ValueError, "disjoint"):
            observations(c)

    def test_holdout_and_worst_case(self):
        self.assertEqual(hold((3,3,0,0),"depth"), {(3,3,0,0),(4,2,0,0)})
        self.assertEqual(hold((2,3,0,0),"depth"), {(3,2,0,0),(2,3,0,0)})
        costs = [[115,130] for _ in range(16)]
        costs[13] = [100,100]
        costs[14] = [10,101]
        self.assertEqual(choose(costs,13),13)
        costs[2] = costs[11] = [99,97]
        self.assertEqual(choose(costs,13),2)
        self.assertEqual(choose(costs,11),11)

    def test_anchor_includes_only_intervening_cpu_work(self):
        events = [("post",(1,3),8,12),("sync",(1024,),4,50),
                  ("carry",(45,22528,1,2,63),3,70),("read_join",(),3,5),
                  ("end",(),13,0)]
        a = anchor(events,1,46)
        self.assertEqual((a["post_end"],a["read_lo"],a["total"]),(20,150,130))
        self.assertEqual(a["spent"],dict(exposed=57,work=63,host_gap=10,read_cost=0))
        with self.assertRaisesRegex(ValueError,"missing carry poll"):
            anchor(events[:3]+events[4:],1,46)


if __name__ == "__main__":
    unittest.main()

"""Hand-computable occupancy examples including unsupported spans."""
import unittest
from collections import defaultdict

from .token_activity import analyze, queue, track
from .test_token_occupancy import page


def fixture():
    events = page()
    events[1]["ring_slot"] = 8
    events.extend([
        dict(kind="early_publish", start=0, end=1, head=8, tail=9, ring_cuts=[[8,1]]),
        dict(kind="pi", start=14, len_lo=15, launch_hi=15.5, join_start=17, end=18, bytes=4),
        dict(kind="head_consumer", start=15, end=17.5),
        dict(kind="head_sweep", start=14, end=18, additive=True),
        dict(kind="host_gap", start=0, end=14, additive=True),
        dict(kind="unassigned_fixed_envelope", start=18, end=19, additive=True)
    ])
    run = dict(wall=19, events=events, layers=[dict(demand_start=5,demand_count=9)])
    def adapter(known):
        return dict(basis=dict(clock_hz=1000), runs={"x":dict(
            cpu=[], rsp=[], sp_dma=[], pi_wire=known)})
    return dict(clock_hz=1000, runs={"x":run}), adapter([]), adapter([[15.5,17]])


class Tracks(unittest.TestCase):
    def test_touching_overlap_and_unknown(self):
        lane = track("test","",12,[(3,6),(2,4),(6,7)],[(1,10)])
        self.assertEqual(lane["busy"],[(2,7)])
        self.assertEqual(lane["unknown"],[(1,2),(7,10)])
        self.assertEqual(lane["idle"],[(0,1),(10,12)])
        self.assertEqual(lane["stats"]["idle"]["longest"],(10,12))

    def test_all_unresolved_never_idle(self):
        lane = track("test","",5.5,[],[(0,5.5)])
        self.assertIsNone(lane["stats"]["busy"]["longest"])
        self.assertEqual(lane["stats"]["idle"]["count"],0)

    def test_reject_bad_ownership_and_edges(self):
        for rows in ([(1,7)],[(1,4)],[(3,2)],[(2,float("nan"))]):
            with self.assertRaises(ValueError):
                track("test","",6,rows,[(2,6)])

    def test_wrap_gap_and_later_publication(self):
        k = defaultdict(list)
        k["demand_publish"] = [dict(head=63,tail=65,ring_cuts=[[63,1],[0,1]],end=1),
                               dict(head=64,tail=66,ring_cuts=[[1,1]],end=7)]
        k["sd_service"] = [dict(job=j,ring_slot=j%64,start=s,end=s+1)
                           for j,s in ((63,1),(64,4),(65,8))]
        self.assertEqual(queue(k),[(1,5),(7,9)])
        k["sd_service"][1]["ring_slot"] = 1
        with self.assertRaises(ValueError):
            queue(k)

    def test_publication_invariants(self):
        k = defaultdict(list)
        p = dict(head=0,tail=1,ring_cuts=[[0,1]],end=1)
        for variants in ([p], [p,p], [dict(p,tail=2)], [dict(p,tail=64,ring_cuts=[[0,64]])]):
            k["early_publish"] = variants
            with self.assertRaises(ValueError):
                queue(k)

    def test_lower_bound_and_held_time(self):
        data = analyze(*fixture())["runs"]["x"]
        r = data["resources"]
        self.assertEqual(data["pi_held"],[(9,10)])
        self.assertEqual(r["pi_wire"]["busy"],[(7,9),(15.5,17)])
        self.assertEqual(r["pi_wire"]["unknown"],[(15,15.5),(17,19)])
        self.assertEqual(r["sd_dat"]["unknown"],[(1,4),(18,19)])
        self.assertEqual(r["sd_queue"]["busy"],[(1,4)])
        for lane in r.values():
            self.assertEqual(sum(x["ticks"] for x in lane["stats"].values()),19)
            self.assertEqual(lane["unknown"][-1][1],19)

    def test_wrong_fragment_and_clock(self):
        t,e,h = fixture()
        h["runs"]["x"]["pi_wire"] = [[15,17]]
        with self.assertRaisesRegex(ValueError,"launch"):
            analyze(t,e,h)
        h["basis"]["clock_hz"] = 5
        with self.assertRaisesRegex(ValueError,"clocks"):
            analyze(t,e,h)

    def test_inner_work_outside_consumer(self):
        t,e,h = fixture()
        e["runs"]["x"]["rsp"] = [[5,8]]
        with self.assertRaisesRegex(ValueError,"owner"):
            analyze(t,e,h)


if __name__ == "__main__":
    unittest.main()

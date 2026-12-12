"""Bank lifetime, byte identity and replacement checks for the opt-in simulator."""
import unittest
from .l1_stream import BufferPlan, simulate
from .l1_rsp import simulate as panels
from .l1_tick import Config


def cfg(w):
    return Config(shape="deep512", adapters="both", gemv_mmac=200, panel_tiles=w)


def check(test, width, buffers, events):
    info,schedule,graph = simulate(cfg(width),buffers=buffers,events=events)
    spans = {s.name:s for s in schedule.spans}
    alloc = info["allocation"]
    regions = sorted(alloc["spans"].values())
    test.assertTrue(all(a[1] <= b[0] for a,b in zip(regions,regions[1:])))
    test.assertEqual(alloc["rdram_margin"],7_597_480-max(s[1] for s in regions))
    owners = {}
    loaded = {}
    # Follow actual times, including a final cached read before the next replacement.
    for x in sorted(spans.values(),key=lambda s:s.start):
        test.assertTrue(all(spans[d].end <= x.start for d in x.dependencies))
        v = graph.labels[x.name]
        if v["stage"] not in ("weights","retained"):
            continue
        bank = v["bank"]
        low,high = alloc["spans"][bank]
        test.assertTrue(low==v["addr"] and low%8==0 and low+v["bytes"]<=high)
        if v["route"]:
            test.assertLessEqual(spans[v["route"]].end, x.start)
        if v["stage"] == "weights":
            test.assertEqual(v["release"],owners.get(bank))
            if bank in owners:
                test.assertLessEqual(spans[owners[bank]].end,x.start)
            loaded[bank] = x.name
        elif v["incoming"]:
            test.assertNotIn(bank,loaded)
        else:
            test.assertIn(loaded[bank],x.dependencies)
        owners[bank] = x.name.rsplit(".",1)[0]+".done"
    test.assertEqual(info["traffic"]["projection_mac"],52_494_336)
    return info


class StreamTest(unittest.TestCase):
    def test_two_banks_equal_fused_baseline(self):
        expected,prior,_ = panels(cfg(72))
        result,schedule,_ = simulate(cfg(72))
        for k in ("traffic","allocation","ticks","busy_ms","removal_delta_ms"):
            self.assertEqual(result[k], expected[k])
        self.assertEqual(list(schedule.spans),list(prior.spans))

    def test_ring_credits_and_overflow(self):
        for width,n in [(72,2),(96,2),(64,3),(40,4),(24,6)]:
            result = check(self,width,BufferPlan(banks=n),())
            self.assertEqual(result["traffic"]["weight_pi"],13_737_984)
        with self.assertRaisesRegex(ValueError, "RDRAM"):
            simulate(cfg(72),buffers=BufferPlan(3))

    def test_carry_across_hits_and_replacement(self):
        pairs = [(4,7),(4,3),(6,2)]
        first = BufferPlan(letter="D",parts=(1,))
        events,old = first.replay(pairs,7)
        self.assertEqual((events,old),((0,1,-1),4))
        sticky = BufferPlan(letter="D",parts=(1,),policy="sticky")
        events,old = sticky.replay(pairs,7)
        self.assertEqual((events,old),((2,0,0),6))
        info = check(self,72,sticky,events)
        self.assertEqual(info["traffic"]["retained_bytes"],56*1032)
        self.assertEqual(info["allocation"]["rdram_margin"],2664)
        events,old = sticky.replay([(6,4),(3,6),(6,8)], old)
        self.assertEqual((events,old),((1,2,1),6))
        info = check(self,72,sticky,events)
        self.assertEqual(info["traffic"]["retained_bytes"],3*56*1032)
        multi = BufferPlan(letter="E",parts=(0,1,2,3),policy="sticky")
        info = check(self,32,multi,(0,2,1))
        self.assertEqual(info["traffic"]["weight_pi"],13_737_984-2*128*1032)
        self.assertEqual(info["traffic"]["retained_requests"],8)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            BufferPlan(letter="X",parts=(1,))
        sticky = BufferPlan(letter="C",parts=(0,),policy="sticky")
        with self.assertRaises(ValueError):
            sticky.replay([(0,2),(3,5),(0,0)])
        with self.assertRaises(ValueError):
            simulate(cfg(48),buffers=sticky,events=(0,1,-1))
        with self.assertRaises(ValueError):
            simulate(cfg(48),buffers=BufferPlan(letter="E",parts=(3,)),events=(0,1,-1))

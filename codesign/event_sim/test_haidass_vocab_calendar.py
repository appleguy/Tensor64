"""Checks for isolated and transferred HVW prices. All fixtures are synthetic."""
from dataclasses import replace
from unittest.mock import patch
import unittest

from . import haidass_vocab_calendar as c
from . import haidass_vocab_issue as v


def sample():
    clocks = dict(w0=40, f0=7, w1=30, f1=5)
    rows = []
    for i,arm in enumerate("odggdoodggdo"):
        pi = [dict(turn=3, issue=4, gaps=5, join=999 if j==1 else 6, saw_busy=j==1)
              for j in range(3)]
        rows.append(dict(id=i, arm=arm, warmup=i<3, wall=1000+i-6,
                         w=[dict(total=40),dict(total=30)],f=[dict(total=7),dict(total=5)],
                         pi=pi,clear=3))
    prices = {arm:dict(clocks,wall=1000+offset) for arm,offset in zip("odg",range(3))}
    return dict(target="haidass-vocab-window",zhash=c.PIN,cases=rows,clocks=prices)


def synthetic():
    bands = tuple((i*131072,(i%7)*v.BAND,2*max(i-6,0)) for i in range(c.N))
    reads = []
    for i,(cart,dest,ready) in enumerate(bands[1:],1):
        parts = (8,v.BAND-8) if i==1 else (v.BAND,)
        x = 0
        for n in parts:
            reads.append(v.Piece(i*v.BAND+x,n,cart+x,dest+x,4,46,ready))
            x += n
    stops = (1,2,4)+tuple(2*i for i in range(3,c.N))
    return v.Head(tuple(reads),(10,5)*c.N,37500,stops,0,bands,0,())


class Clock(unittest.TestCase):
    def test_first_activation_paid_once(self):
        clocks = sample()["clocks"]["o"]
        visits = c.services(clocks,invalidate=2)
        self.assertEqual(len(visits),576)
        self.assertEqual(visits[:6],(40,7,30,5,30,7))
        self.assertEqual(sum(visits),82+286*37)

    def test_busy_poll_is_not_recharged(self):
        receipt = sample()
        rows,clocks,header = c.controls(receipt)
        self.assertEqual((len(rows),clocks["f0"],header),(9,7,19))
        receipt["cases"][3]["pi"][1]["join"] = 100000
        self.assertEqual(c.controls(receipt)[-1],19)

    def test_unmatched_clock_rejected(self):
        receipt = sample()
        receipt["clocks"]["d"]["f1"] += 1
        with self.assertRaisesRegex(ValueError,"calibration"):
            c.controls(receipt)

    def test_direct_difference_survives(self):
        self.assertEqual(c.splice(999,200,105)-c.splice(999,200,99),6)
        with self.assertRaisesRegex(ValueError,"invalid window"):
            c.splice(199,200,105)

    def test_scratch_does_not_alias_live_row(self):
        self.assertEqual(c.scratch(7487216)["strict_spare"],1720)
        with self.assertRaises(ValueError):
            c.scratch(7530000)

    @patch.object(c,"v",v,create=True)
    def test_ordered_tail_paid_after_first_three(self):
        h = synthetic()
        cpu = c.services(sample()["clocks"]["o"])
        choices = c.pinned_remainder(h.pieces,h.stops,cpu)
        self.assertEqual(choices[:3],h.stops[:3])
        a = c.estimate(h,h.pieces,choices,cpu,10,anchor=77)
        b = c.estimate(h,h.pieces,choices,cpu,10,anchor=98)
        self.assertEqual(a["after_window"],b["after_window"])
        self.assertEqual(a["wall"]-b["wall"],-21)
        self.assertEqual(a["model_only"]["work"],sum(cpu))
        self.assertEqual(a["model_only"]["sample"],37500)

    @patch.object(c,"v",v,create=True)
    def test_replaced_window_removes_three_dispatch_fees(self):
        h = synthetic()
        old = c.estimate(h,h.pieces,h.stops,h.cpu,0,anchor=55)
        fresh = c.estimate(h,h.pieces,h.stops,h.cpu,11,anchor=55)
        self.assertEqual(fresh["wall"]-old["wall"],(len(h.pieces)-3)*11)
        self.assertEqual(fresh["forecast_window"]-old["forecast_window"],33)

    @patch.object(c,"v",v,create=True)
    def test_wrong_join_cannot_transfer(self):
        h = synthetic()
        with self.assertRaisesRegex(ValueError,"open measured boundary"):
            c.pinned_remainder(h.pieces,(1,2,3)+h.stops[3:],h.cpu)
        changed = h.pieces[:2]+(replace(h.pieces[2],size=8),)+h.pieces[3:]
        with self.assertRaisesRegex(ValueError,"open measured boundary"):
            c.pinned_remainder(changed,h.stops,h.cpu)


if __name__ == "__main__":
    unittest.main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.236

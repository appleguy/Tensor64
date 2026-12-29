"""Synthetic rolling receipts with independently generated dense cache bins."""
import unittest

from rolling_cache_receipt import validate
from test_joint_ring_receipt import sample as rolling
from test_scale_cache_receipt import sample as cache


def sample(tokens=(31928,21661,25,7), *, scale):
    tag = "TBKS" if scale else "TBKR"
    raw = rolling(tokens, active=True).replace("TBRW", tag).replace("tbrw29", tag.lower()+"29")
    rows = raw.splitlines()
    bins = [tag+r[4:] for r in cache(tokens, scale=True).splitlines()
            if r[4:].startswith((",DCACHE,", ",SCALE,"))]
    if not scale:
        bins = [r.replace("indexed=25,", "indexed=0,").replace("indexed=1,", "indexed=0,")
                for r in bins]
    rows[-3:-3] = bins
    return "\n".join(rows)


class RollingCache(unittest.TestCase):
    def test_stops_and_cap(self):
        for ids in ((7,), (3,1), (8,2,7), (3,6,5,1), (8,6,3,9)):
            control = validate(sample(ids, scale=False), scale=False)
            active = validate(sample(ids, scale=True), scale=True)
            self.assertEqual(len(control["phases"]), len(ids)+1)
            for a,b in zip(control["phases"][1:],active["phases"][1:],strict=True):
                self.assertEqual(a["ring"], b["ring"])
                self.assertEqual(sum(s["visits"] for s in a["scale"]), a["direct_bytes"]//16)
                self.assertLess(sum(s["visits"] for s in b["scale"]), a["direct_bytes"]//16)
                if b["i"] >= 2:
                    self.assertEqual(sum(s["visits"] for s in b["scale"]), 99929+485*(b["i"]==2))

    def test_bad_arm_history_and_clocks(self):
        for scale in (True,False):
            raw = sample(scale=scale)
            with self.assertRaises(ValueError):
                validate(raw, scale=not scale)
            with self.assertRaises(ValueError):
                validate(raw, physical=False, scale=scale)
            for old,new in (("full=25","full=24"),(",t=1",",t=0"),
                            ("slot=0,calls=", "slot=1,calls="),("indexed=0","indexed=1"),
                            (",indexed=0,ticks=0",",indexed=0,ticks=1"),
                            ("54425257","54425250"),("SCALE,i=4","SCALE,i=3")):
                self.assertIn(old,raw)
                with self.assertRaises(ValueError):
                    validate(raw.replace(old,new,1),scale=scale)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1

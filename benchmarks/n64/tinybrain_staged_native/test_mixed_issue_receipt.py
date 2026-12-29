"""Synthetic matched mixed-issue receipts with known fanout and natural stops."""
import unittest

from mixed_issue_receipt import validate
from test_joint_ring_receipt import pi_sample


def sample(tokens=(31928, 21661, 25, 7), *, active=True, tag=None):
    tag = tag or ("TBMS" if active else "TBMC")
    aux = tag.encode().hex()
    raw = pi_sample(tokens, active=False).replace("TBR0", tag)
    rows = raw.replace("tbr029", tag.lower()+"29").replace("54425250", aux).splitlines()

    def add(row):
        rows.insert(-3, tag+","+row)

    end = len(tokens)+1
    for i in range(end):
        primary, secondary = (
            ((0,0,0), (0,0,0)) if i == 0 else
            ((3240,99310080,25), (1652,43280384,1)) if i == 1 else
            ((1018,33808384,25), (1018,33788416,0)))
        for slot, (n, size, indexed) in enumerate((primary, secondary, (2,1536,0))):
            add(f"DCACHE,i={i},slot={slot},calls={n},bytes={size},indexed={indexed},ticks={int(slot==2)}")
    for i in range(end):
        bins = (
            [(0,)*7]*2 if i == 0 else
            [(25,1780,528,552,48,307,0), (1,944,366,341,0,0,0)] if i == 1 else
            [(25,540,138,138,24,153,0), (0,552,144,144+int(i==2),24,153,int(i>2))])
        for slot, (f,q,d,h,v,b,t) in enumerate(bins):
            add(f"SCALE,i={i},slot={slot},full={f},q4={q},d4={d},d6={h},v={v},h={b},t={t}")
    for i in range(1,end):
        counts = ([(75,5493),(1,307),(12,1092),(1,39),(261,29819)] if i==1 else
                  [(24,264),(1,307),(12,36),(1,39),(108,1284)])
        for page,(load,reuse) in zip((2,3,4,5,8), counts):
            add(f"IMEM,i={i},id={page},load={load},reuse={reuse},ticks={load}")
        digest = "0ad28351" if i==1 else "25e5757f"
        add(f"IMEM_END,i={i},drain={349 if i==1 else 145},hash={digest}")
    for i,(q,h) in enumerate([(0,0),(8,12),(0,0),(14,18)][:len(tokens)],1):
        n = q+h
        total = n*28
        add(f"XPI,i={i},pi={total},overlap={26*n if active else 0},join={total},use={total},"
            f"release={total},slot0={14*n},slot1={14*n},bytes={q*686080+h*784384},"
            f"gate={16*n},down_q4={12*q},down_half={12*h}")
    return "\n".join(rows)


class TestMixed(unittest.TestCase):
    def test_matched(self):
        for tokens in ((1,), (42,7), (3,4,1), (31928,21661,25,7), (4,5,6,8)):
            for active in (True,False):
                raw = sample(tokens, active=active)
                r = validate(raw.splitlines(), active=active)
                self.assertEqual(r["terminal"], raw.splitlines()[-1])
                self.assertEqual(len(r["phases"]), len(tokens)+1)
                for p in r["phases"][1:]:
                    self.assertEqual(p["rpi"]["early"],0)
                    self.assertEqual(p["xpi"]["overlap"],p["xpi"]["pi"]//28*26 if active else 0)

    def test_namespace(self):
        raw = sample(tag="TBMX")
        for bad in (raw, sample(active=False), sample().splitlines()[-1],
                    "TBMX,END,cases=8,runs=8,bad=0,drain=1", "TBMS,NO_CART,issued=0"):
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaises(ValueError):
            validate(sample(), physical=False)

    def test_mutations(self):
        raw = sample()
        for field in ("aux=54424d53", "build=tbms29", "early=0,busy_use",
                      "calls=1652", "indexed=25", "d6=341", "hash=25e5757f",
                      "drain=145", "reuse=1284", "overlap=520", "down_half=144"):
            self.assertIn(field,raw)
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate(raw.replace(field,field.replace("=", "=1"),1))
        for kind in ("DCACHE","SCALE","IMEM","IMEM_END","XPI"):
            row = next(r for r in raw.splitlines() if r.startswith(f"TBMS,{kind},"))
            for changed in ("",row+"\n"+row,row+",extra=1"):
                with self.assertRaises(ValueError):
                    validate(raw.replace(row,changed))


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1

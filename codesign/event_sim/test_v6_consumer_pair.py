"""Endpoint and signed consumer cost regression tests."""
import unittest
from . import v6_consumer_pair as p


def fixture():
    rows = []
    for shape,n in p.N.items():
        for i,arm in enumerate(p.ORDER):
            work = 500 if i == 0 else 150+(arm == "a")*(10 if i != 2 else -1)
            start = 2**32-100
            index = len(rows)
            rows.append(dict(id=index, arm=arm, shape=shape, warm=int(i == 0), work=work,
                        bytes=n if arm=="a" else 0, issue=20, tail=20, total=work+40, act=10, drain=5,
                        pi=dict(first=1, last=1, busy_lo=20+work, idle_hi=work+39, end=5, len=3),
                        stamp=dict(id=index,start=start,work_start=start+20,
                                   tail_start=work-80,end=work-60)))
    prep = dict.fromkeys(p.N,{})
    return dict(status="complete", evidence="physical-capture", target="v6-consumer-count",
                state="v6-consumer-count",rom_zhash=p.ROM, readback_verified=True,
                sram_before="preserved",sram_after="preserved",result=dict(cases=rows,preparation=prep,profiles=prep,
                count=[dict(nops=k,minus1=0,plus1=64 if k==0 else 0,equal=64 if k==0 else 128,
                       samples=128,other=0) for k in (0,1,2,4)],
                count_cpu=dict(prid=2832),terminal="V6P,END,mode=image_c,cases=32,errors=0",timing_usable=True))


class Pair(unittest.TestCase):
    def test_signed(self):
        report = p.score(fixture())
        s = report["clocks"]["gate4"]
        self.assertEqual((s["idle"], s["low"], s["work_delta"], s["busy_ends"]), (150,-1,10,3))
        self.assertEqual(report["metrics"]["gap0_disagree"],64)

    def test_bad_capture(self):
        for field, val in (("rom_zhash", "prior"),("status","failed"),("sram_after","different")):
            with self.assertRaises(ValueError):
                p.score(dict(fixture(), **{field:val}))
        receipt=fixture()
        receipt["result"]["cases"][3]["stamp"]["end"] += 1
        with self.assertRaises(ValueError):
            p.score(receipt)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24

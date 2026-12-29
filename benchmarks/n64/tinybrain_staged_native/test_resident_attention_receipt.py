"""Separate demand and warm phases, real stop and capped envelope."""
import unittest
from test_resident_receipt import sample as head_sample
from resident_attention_receipt import validate


def sample(tokens=(31928,21661,25,7)):
    raw=head_sample(tokens).replace("TBRH","TBRQ").replace("tbrh28","tbrq28")
    rows=[]
    for row in raw.splitlines():
        if ",STATE," in row:
            stages=int(row.split(",stages=")[1].split(",")[0])
            row=row.replace(f"stages={stages}",f"stages={stages-384*(len(tokens)-1)}")
        if ",op=0," in row:
            row=row.replace("rail=20,sd=9,pi=4","rail=18,sd=8,pi=3").replace(
                "rail=21,sd=10,pi=4","rail=20,sd=10,pi=3").replace("wall=60,","wall=59,")
        if ",op=3," in row and ",i=0," not in row:
            row=row.replace("rail=0,sd=0,pi=0","rail=1,sd=0,pi=1")
            if ",i=1," in row:
                row=row.replace("wall=1,reader=1,copy=0,rail=1,sd=0","wall=2,reader=2,copy=0,rail=2,sd=1")
        rows.append(row)
        if ",RES," in row:
            rows.append(row.replace(",RES,",",QKV,").replace("308","384").replace("20165120","12140544"))
    return "\n".join(rows)


class TestAttention(unittest.TestCase):
    def test_accounting(self):
        for ids in ((1,),(19,7),(4,3,9,12),(31928,21661,25,7)):
            result=validate(sample(ids))
            for i,p in enumerate(result["phases"]):
                self.assertEqual(p["pi_bytes"]-p["sd_bytes"],32305664 if i>=2 else 0)
            self.assertEqual(result["state"]["stages"],sum(p["sd_calls"] for p in result["phases"]))

    def test_reject(self):
        for a,b in (("hits=384","hits=0"),("fill_bytes=12140544","fill_bytes=12140543"),
                    ("ready=384","ready=383"),("hit_bytes=20165120","hit_bytes=0"),
                    ("QKV,i=3","QKV,i=2"),("t2=25","t2=1")):
            with self.assertRaises(ValueError):
                validate(sample().replace(a,b,1))

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24

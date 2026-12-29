"""Synthetic demand fill and cross-phase service checks."""
import unittest
from test_three_receipt import example
from resident_receipt import validate


def sample(tokens=(31928,21661,25,7)):
    raw=example(tokens).replace("TBM3","TBRH").replace("tbm328","tbrh28")
    rows=[]
    for row in raw.splitlines():
        if ",STATE," in row:
            n=int(row.split(",calls=")[1].split(",")[0])
            row=row.replace(f"stages={n}",f"stages={n-308*(len(tokens)-1)}")
        if ",op=0," in row and ",i=0," not in row:
            row=row.replace("rail=22,sd=10,pi=5", "rail=20,sd=9,pi=4" if ",i=1," in row
                            else "rail=21,sd=10,pi=4")
        if ",op=9," in row and ",i=0," not in row:
            row=row.replace("rail=0,sd=0,pi=0","rail=1,sd=0,pi=1")
            if ",i=1," in row:
                row=row.replace("wall=1,reader=1,copy=0,rail=1,sd=0","wall=2,reader=2,copy=0,rail=2,sd=1")
                rows=[s.replace("i=1,op=0,wall=61","i=1,op=0,wall=60") for s in rows]
        rows.append(row)
        if ",RAIL," in row:
            i=int(row.split(",i=")[1].split(",")[0])
            rows.append(f"TBRH,RES,i={i},fills={308*(i==1)},hits={308*(i>1)},"
                        f"fill_bytes={20165120*(i==1)},hit_bytes={20165120*(i>1)},ready={308*(i>0)}")
    return "\n".join(rows)


class TestResident(unittest.TestCase):
    def test_three(self):
        for ids in ((7,), (19,1), (11,10,2,3), (31928,21661,25,7)):
            result=validate(sample(ids))
            for i,p in enumerate(result["phases"]):
                self.assertEqual(p["pi_bytes"]-p["sd_bytes"],20165120 if i>=2 else 0)
            self.assertEqual(result["state"]["stages"],sum(p["sd_calls"] for p in result["phases"]))

    def test_reject(self):
        for a,b in (("fills=308","fills=307"), ("hits=308","hits=0"),
                    ("hit_bytes=20165120","hit_bytes=20165119"), ("stages=","stages=9"),
                    ("ready=308","ready=0"), ("stop=1","stop=0"), ("RES,i=3","RES,i=2")):
            with self.assertRaises(ValueError):
                validate(sample().replace(a,b,1))
        with self.assertRaises(ValueError):
            validate("TBRH,NO_CART,issued=0")

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24

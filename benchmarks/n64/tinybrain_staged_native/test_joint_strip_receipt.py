"""Synthetic timing and negative tests for the matched Q4 guests."""
import re
import unittest

from joint_strip_receipt import validate
from test_down_pages_receipt import sample as down
from test_joint_cache_receipt import sample as cache


def sample(tokens=(31928,21661,25,7), *, active, donor=None):
    tag = "TB4S" if active else "TB4C"
    raw = donor or down(tokens,active=True)
    if not donor:
        # Make room for the nested projection clocks in the tiny fixture.
        raw = re.sub(r"(,op=(?:3|5|7),wall=)(\d+)",
                     lambda m:m[1]+str(int(m[2])+100),raw)
        raw = raw.replace(",ticks=100,",",ticks=400,")
        raw = re.sub(r",total=(\d+)",lambda m:",total="+str(int(m[1])+300*(1+len(tokens))),raw)
    bare = "\n".join(s for s in raw.splitlines() if not s.startswith(("TBDE,PAGES,","TBDE,DPAGE,")))
    bare = bare.replace("TBDE,","TBJA,").replace("tbde29","tbja29")
    bins = [s.replace("TBCX,",tag+",") for s in cache(indexed=True,donor=bare).splitlines()
            if ",DCACHE," in s]
    rows = raw.replace("TBDE,",tag+",").replace("tbde29",tag.lower()+"29").splitlines()
    pos = next(j for j,s in enumerate(rows) if ",PAGES," in s)
    rows[pos:pos] = bins
    n = sum(",DPAGE," in s for s in rows)
    for i in range(1,n+1):
        counts = (3048,1104,3048,8128,8128,6624) if i==1 else (144,48,144,384,384,288)
        for role,calls in enumerate(counts):
            rows.insert(-3,f"{tag},QSTRIP,i={i},r={role},calls={calls},ticks=30,first=6,"
                           f"fold=3,tiles={16 if role==5 else 24}")
    rows.insert(-3,f"{tag},QCHECK,strip={int(active)},mask=63,words=384,diff=0,ticks=1")
    return "\n".join(rows)


class TestStrip(unittest.TestCase):
    def test_stops_and_cap(self):
        for ids in ((7,), (4,1), (4,6,7), (4,6,5,7), (4,6,5,3)):
            for active in (False,True):
                raw = sample(ids,active=active)
                result = validate(raw,active=active)
                self.assertEqual(len(result["phases"]),1+len(ids))
                self.assertEqual(result["terminal"],raw.splitlines()[-1])
                self.assertEqual(result["qcheck"]["strip"],active)
                with self.assertRaises(ValueError):
                    validate(raw,active=not active)

    def test_reject(self):
        raw = sample(active=True)
        for old,new in (("calls=6624,","calls=6612,"),("tiles=16","tiles=24"),
                        ("first=6","first=2"),("ticks=30,first","ticks=101,first"),
                        ("mask=63","mask=62"),("words=384","words=383"),
                        ("diff=0","diff=1"),("diff=0,ticks=1","diff=0,ticks=3"),
                        ("strip=1","strip=0"),("indexed=346","indexed=0"),
                        ("QSTRIP,i=2,r=1","QSTRIP,i=2,r=2"),("QCHECK","QSTRIP")):
            changed = raw.replace(old,new,1)
            self.assertNotEqual(raw,changed)
            with self.assertRaises(ValueError):
                validate(changed,active=True)
        for kind in ("QSTRIP","QCHECK","DCACHE","PAGES","DPAGE"):
            rows = raw.splitlines()
            del rows[next(i for i,row in enumerate(rows) if ","+kind+"," in row)]
            with self.assertRaises(ValueError):
                validate(rows,active=True)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79

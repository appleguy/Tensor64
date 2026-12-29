"""Derive synthetic down posts independently from per-phase transfer volume."""
import unittest

from down_pages_receipt import validate
from joint_pages_receipt import validate as pages
from test_joint_pages_receipt import sample as gate


def sample(tokens=(31928,21661,25,7), *, active, donor=None):
    raw = donor or gate(tokens,active=True)
    old = "TBY2" if donor else "TBJY"
    phases = pages(raw,active=True,timed=bool(donor))["phases"][1:]
    tag = "TBDE" if active else "TBDP"
    rows = raw.replace(old+",",tag+",").replace(old.lower()+"29",tag.lower()+"29").splitlines()
    for p in phases:
        exp = p["resident_expert"]
        n = exp["bypass"]//28
        half = (exp["bypass_bytes"]-n*686080)//98304
        before = n*11 if active else 0
        rows.insert(-3,f"{tag},DPAGE,i={p['i']},a={6*n},b={6*n},before={before},"
                       f"after={11*n-before},q4={n-half},q6={half}")
    return "\n".join(rows)


class TestDownPages(unittest.TestCase):
    def test_scope(self):
        for ids in ((7,), (4,1), (4,6,7), (4,6,5,7), (4,6,5,3)):
            for arm in (False,True):
                raw = sample(ids,active=arm)
                result = validate(raw,active=arm)
                self.assertEqual(len(result["phases"]),1+len(ids))
                self.assertEqual(result["terminal"],raw.splitlines()[-1])
                with self.assertRaises(ValueError):
                    validate(raw,active=not arm)
                for key in ("a","b","before","after","q4","q6"):
                    row = next(s for s in raw.splitlines() if ",DPAGE," in s)
                    with self.assertRaises(ValueError):
                        validate(raw.replace(row,row.replace(","+key+"=",","+key+"=99")),active=arm)
                with self.assertRaises(ValueError):
                    validate(raw.replace(",PAGES,",",DPAGE,",1),active=arm)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79

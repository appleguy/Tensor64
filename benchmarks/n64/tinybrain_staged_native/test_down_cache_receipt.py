"""Synthetic bins on a full early-down receipt."""
import unittest

from down_cache_receipt import validate
from test_down_pages_receipt import sample as down
from test_joint_cache_receipt import sample as cache


def sample(tokens=(31928,21661,25,7), *, indexed, donor=None):
    tag = "TBDX" if indexed else "TBDK"
    raw = donor or down(tokens,active=True)
    base = "\n".join(s for s in raw.splitlines() if not s.startswith(("TBDE,PAGES,","TBDE,DPAGE,")))
    base = base.replace("TBDE,","TBJA,").replace("tbde29","tbja29")
    bins = [tag+s[4:] for s in cache(indexed=indexed,donor=base).splitlines() if ",DCACHE," in s]
    rows = raw.replace("TBDE,",tag+",").replace("tbde29",tag.lower()+"29").splitlines()
    pos = next(j for j,s in enumerate(rows) if ",PAGES," in s)
    rows[pos:pos] = bins
    return "\n".join(rows)


class TestDownCache(unittest.TestCase):
    def test_all_lengths(self):
        for tokens in ((7,), (4,1), (4,6,7), (4,6,5,7), (4,6,5,3)):
            for indexed in (False,True):
                raw = sample(tokens,indexed=indexed)
                result = validate(raw,indexed=indexed)
                self.assertEqual(result["terminal"],raw.splitlines()[-1])
                self.assertEqual(len(result["phases"]),len(tokens)+1)
                self.assertTrue(all(not p["dpage"]["after"] for p in result["phases"][1:]))
                with self.assertRaises(ValueError):
                    validate(raw,indexed=not indexed)

    def test_mismatches(self):
        raw = sample(indexed=True)
        for old,new in (("indexed=346","indexed=0"), ("DCACHE,i=0","DCACHE,i=1"),
                        ("DPAGE,i=1","DPAGE,i=0"),("slot=2","slot=1"),
                        ("DCACHE","PAGES"),("ticks=0","ticks=1")):
            changed = raw.replace(old,new,1)
            self.assertNotEqual(raw,changed)
            with self.assertRaises(ValueError):
                validate(changed,indexed=True)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1

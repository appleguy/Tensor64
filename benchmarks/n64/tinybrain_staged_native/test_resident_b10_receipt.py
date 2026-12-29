"""Both b10 policies use the live chain including early STOP and a cap."""
import unittest
from test_resident_expert_receipt import sample
from resident_b10_receipt import validate

OUTPUT=(4239,31921,342,329,3303,297,323,16085,621,31920,25,7)


def fixture(tokens=OUTPUT,tag="TB10"):
    rows=[]
    for row in sample(tokens).replace("TBRX",tag).replace("tbrx28",tag.lower()+"28").splitlines():
        if ",IDS," in row:
            tail="".join(f"t{i}={tokens[i] if i<len(tokens) else 0}," for i in range(4,12))
            row=row.replace("setup=",tail+"setup=")
        if ",i=1," in row:
            row=row.replace("projects=16256","projects=17664").replace("djobs=12192","djobs=13248")
            row=row.replace("ajobs=8304","ajobs=9024")
        rows.append(row.replace("prompt=23","prompt=25"))
    return "\n".join(rows)


class B10(unittest.TestCase):
    def test_phases(self):
        for tag in ("TB10","TBF0"):
            for tokens in ((1,), (9,7), (8,5,4,6,1), OUTPUT, tuple(range(10,22))):
                x=validate(fixture(tokens,tag))
                self.assertEqual(x["media"]["build"],tag.lower()+"28")
                self.assertEqual(len(x["phases"]),len(tokens)+1)
                self.assertEqual([p["output"] for p in x["phases"][2:]],list(tokens[1:]))

    def test_corrupt(self):
        for a,b in (("t11=7","t11=9"),("steps=11","steps=10"),("t10=25","t10=1"),
                    ("prompt=25","prompt=23"),("TB10,EXP","TBF0,EXP"),("i=12,","i=11,"),
                    ("ajobs=9024","ajobs=8304"),("projects=17664","projects=16256"),
                    ("djobs=13248","djobs=12192"),("hits=840","hits=839")):
            with self.subTest(a=a), self.assertRaises(ValueError):
                validate(fixture().replace(a,b,1))
        for bad in (fixture(OUTPUT[:-1]),fixture((8,7,9,1)),sample(),"TB10,NO_CART,issued=0"):
            with self.assertRaises(ValueError):
                validate(bad)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24

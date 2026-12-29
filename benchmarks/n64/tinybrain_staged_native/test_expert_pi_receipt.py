"""Exercise XPI phase binding, both resident shapes, and schedule isolation."""
import unittest

from expert_pi_receipt import validate
from test_joint_attention_receipt import sample as attention


def sample(tokens=(31928,21661,25,7), *, active):
    tag = "TBXE" if active else "TBXR"
    rows = attention(tokens,active=True).replace("TBJA,",tag+",").replace("tbja29",tag.lower()+"29").splitlines()
    for i,(q,h) in enumerate([(0,0),(8,12),(0,0),(14,18)][:len(tokens)],1):
        total = q+h
        pi = 28*total
        rows.insert(-3,f"{tag},XPI,i={i},pi={pi},overlap={26*total if active else 0},"
                    f"join={pi},use={pi},release={pi},slot0={pi//2},slot1={pi//2},"
                    f"bytes={q*686080+h*784384},gate={16*total},down_q4={12*q},down_half={12*h}")
    return "\n".join(rows)


class TestExpertPI(unittest.TestCase):
    def test_stop_cap(self):
        for tokens in ((7,), (3,1), (3,6,7), (3,6,9,1), (3,6,9,5)):
            a,b = [validate(sample(tokens,active=x),active=x) for x in (True,False)]
            for p,q in zip(a["phases"][1:],b["phases"][1:]):
                self.assertEqual(p["xpi"].pop("overlap"),26*(p["xpi"]["pi"]//28))
                self.assertEqual(q["xpi"].pop("overlap"),0)
                self.assertEqual(p,q)

    def test_bad(self):
        for active in (True,False):
            raw = sample(active=active)
            row = next(r for r in raw.splitlines() if ",XPI,i=2," in r)
            for field in row.split(",")[2:]:
                k,v = field.split("=")
                with self.subTest(field=field), self.assertRaises(ValueError):
                    validate(raw.replace(row,row.replace(","+field,f",{k}={int(v)+1}")),active=active)
            for bad in (raw.replace(row+"\n",""), raw.replace(row,row+"\n"+row),
                        raw.replace(row,"TBJA"+row[4:]),raw.replace("overlap=336","overlap=0"),
                        raw.replace("down_q4=96,down_half=144","down_q4=144,down_half=96")):
                with self.assertRaises(ValueError):
                    validate(bad,active=active)
            with self.assertRaises(ValueError):
                validate(raw,active=not active)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1

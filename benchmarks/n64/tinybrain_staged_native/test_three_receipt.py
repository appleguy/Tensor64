"""Multi-step envelope tests with synthetic counters."""
import unittest
from test_projection_receipt import sample
from three_receipt import validate


def example(tokens=(31928,21661,25,7)):
    raw=sample(True).replace("TBMA","TBM3").replace("tbma28","tbm328").splitlines()
    n=len(tokens)-1
    rows=raw[:34]
    for i in range(2,2+n):
        rows.extend(row.replace(",i=2,",f",i={i},") for row in raw[34:50])
    calls=sum(int(row.split(",calls=")[1].split(",")[0]) for row in rows if ",PHASE," in row)
    stop=int(tokens[-1] in (1,7))
    a,b,c=(*tokens[1:],0,0,0)[:3]
    rows.extend([f"TBM3,IDS,prefill={tokens[0]},steps={n},stop={stop},t1={a},t2={b},t3={c},setup=1,finish=2,total={203+100*n}",
                 f"TBM3,STATE,calls={calls},stages={calls},arms={calls},restores={calls},mode=0x5b060004,boot=0x03071240,quiesced=1,error=0",
                 f"TBM3,END,prompt=23,steps={n},stop={stop},bad=0,drain=1,release=1"])
    return "\n".join(rows)


class TestThree(unittest.TestCase):
    def test_stop_and_cap(self):
        for ids in ((1,), (7,), (10,7), (10,0,1), (22,42,12,9), (31928,21661,25,7)):
            r=validate(example(ids))
            self.assertEqual(len(r["phases"]),1+len(ids))
            self.assertEqual([(p["input"],p["output"]) for p in r["phases"][2:]],
                             list(zip(ids,ids[1:])))

    def test_bad(self):
        for ids in ((2,), (1,7), (4,5), (4,7,6,7), (2,5,9,32000)):
            with self.assertRaises(ValueError):
                validate(example(ids))
        for a,b in (("t3=7","t3=9"),("steps=3","steps=2"),("total=503","total=504"),
                    ("scans=39","scans=38"),("OP,i=4","OP,i=3"),("bad=0","bad=1"),
                    ("t2=25","t2=1"),("d4=288","d4=289")):
            with self.assertRaises(ValueError):
                validate(example().replace(a,b))
        with self.assertRaises(ValueError):
            validate("TBM3,NO_CART,issued=0")


if __name__=="__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24

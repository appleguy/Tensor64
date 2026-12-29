"""Mock nested windows, no device access."""
import unittest
from mixed_trace_receipt import validate, OPS
from test_mixed_receipt import example


def fixture():
    rows = example().replace("TBMG","TBMT").replace("tbmg28","tbmt28")
    for i,n in enumerate((0,2400,768)):
        rows = rows.replace(f"copies={n+2},bytes={n*28672+1023}", "copies=2,bytes=1023")
        ops = []
        for j,op in enumerate(OPS):
            w, r, c, rail, sd, pi, reads, chunks, sectors = [1]+[0]*8
            if op == "rest":
                w,r,c,rail,sd,pi,reads,chunks,sectors = 61,33,4,22,10,5,1,2,3
            if op == "gate":
                w,r,c,rail,sd,pi,reads,chunks,sectors = 30,16,0,15,10,5,n,n,n*56
                if not n:
                    r,rail,sd,pi=0,0,0,0
                    ops[0] = ops[0].replace("reader=33","reader=48").replace(
                        "rail=22,sd=10,pi=5","rail=37,sd=20,pi=10")
            ops.append(f"TBMT,OP,i={i},op={j},wall={w},reader={r},copy={c},rail={rail},sd={sd},pi={pi},reads={reads},chunks={chunks},sectors={sectors}")
        rows = rows.replace(f"TBMT,MIX,i={i}", "\n".join(ops)+f"\nTBMT,MIX,i={i}")
        rows = rows.replace(f"wb={i}\n",f"wb=0\nTBMT,LAND,i={i},packets={n}\n")
    return rows


class Trace(unittest.TestCase):
    def test_closure(self):
        raw = fixture()
        self.assertEqual(validate(raw)["phases"][2]["operators"]["gate"]["reads"],768)
        for a,b in (("wall=61","wall=60"), ("copy=4","copy=30"), ("sd=10","sd=9"),
                    ("op=5","op=4"), ("op=7","op=8"), ("release=1","release=0"),
                    ("build=tbmt28","build=tbmd28"), ("reads=768","reads=767")):
            with self.subTest(a=a), self.assertRaises(ValueError):
                validate(raw.replace(a,b))

    def test_absent(self):
        s="TBMT,NO_CART,issued=0"
        self.assertEqual(validate(s,physical=False)["issued"],0)
        with self.assertRaises(ValueError):
            validate(s)


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24

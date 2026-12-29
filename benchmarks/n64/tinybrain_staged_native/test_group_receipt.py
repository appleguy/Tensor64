"""Synthetic grouped descriptor clocks. Does not qualify hardware."""
import unittest
from test_route_receipt import example as route
from group_receipt import validate


def example():
    raw=route().replace("TBJR","TBJ2").replace("tbjr28","tbj228")
    rows=[]
    for row in raw.splitlines():
        if ",STATE," in row:
            n=int(row.split(",calls=")[1].split(",")[0])
            row=row.replace(str(n),str(n-3168))
        if ",i=0," not in row:
            row=row.replace("ticks=100,","ticks=50000100,").replace("cache=1,","cache=2,")
            row=row.replace("wall=30,reader=16,copy=0,rail=15,",
                            "wall=50000030,reader=50000016,copy=0,rail=16,")
        rows.append(row.replace("total=303","total=100000303"))
        if ",RAIL," in row:
            i=int(row.split(",i=")[1].split(",")[0])
            n=(0,150,48)[i]
            k=int(bool(n))
            rows.append(f"TBJ2,LIST,i={i},lists={n},issued={8*n},joined={8*n},payloads={16*n},"
                        f"setup={n},stop={n*240000},settle={n*234375}")
            rows.append(f"TBJ2,SPAN,i={i},gate={6*k},up={8*k},exposed={10*k},cache={k},pi={5*k},early={k}")
    return "\n".join(rows)


class TestGroup(unittest.TestCase):
    def test_group(self):
        raw=example()
        step=validate(raw)["phases"][2]
        self.assertEqual(step["sd_bytes"]-step["pi_bytes"],196608)
        self.assertEqual(step["calls"]-step["sd_calls"],384)
        for a,b in (("joined=384","joined=383"),("early=1","early=6"),
                    ("settle=11250000","settle=11249999"),("gate=6","gate=1"),
                    ("stop=11520000","stop=0"),("payloads=768","payloads=384")):
            with self.assertRaises(ValueError):
                validate(raw.replace(a,b))
        with self.assertRaises(ValueError):
            validate("TBJ2,NO_CART,issued=0")

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24

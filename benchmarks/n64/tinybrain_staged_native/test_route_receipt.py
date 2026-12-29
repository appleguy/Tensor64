"""Ordered rank layout on synthetic phase clocks."""
import unittest
from route_receipt import validate
from test_projection_receipt import sample


def example():
    lines=sample(True).replace("TBMA","TBJR").replace("tbma28","tbjr28").splitlines()
    routes=[]
    for i in (1,2):
        for layer in range(12):
            start=23 if i==2 else 22 if layer==11 else 0
            n=1 if start else 23
            experts=4 if start else 16 if layer==10 else 13
            ids="".join(chr(65+j%experts) for j in range(4*n))
            routes.append(f"TBJR,ROUTE,i={i},layer={layer},start={start},n={n},ids={ids}")
    return "\n".join(lines[:-3]+routes+lines[-3:])


class TestRoute(unittest.TestCase):
    def test_routes(self):
        raw=example()
        result=validate(raw)
        self.assertEqual(len(result["routes"]),266)
        self.assertEqual(result["routes"][253],dict(phase=1,layer=11,position=22,ids=[0,1,2,3]))
        for a,b in (("start=22","start=0"),("ids=ABC","ids=AAC"),("ids=ABC","ids=ZBC"),
                    ("ids=ABC","ids=XBC"),("layer=8","layer=7"),("bad=0","bad=1")):
            with self.assertRaises(ValueError):
                validate(raw.replace(a,b,1))

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24

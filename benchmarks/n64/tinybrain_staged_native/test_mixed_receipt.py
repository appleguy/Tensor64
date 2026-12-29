"""Synthetic receipt exercise independent of a live console."""
from pathlib import Path
from runpy import run_path
import unittest

module = run_path(str(Path(__file__).with_name("mixed_receipt.py")))
validate = module["validate"]


def example():
    rows = ["TBMG,MEDIA,build=tbmg28,lba=15668224,n=467552,size=239386336,flags=15,c1=4,init=4,after=4,aux=1",
            "TBMG,PACK,lba=16136448,n=480042,size=245781504,paired=1"]
    for i,b in enumerate((0,150,48)):
        n = 16*b
        rows.extend([
            f"TBMG,PHASE,i={i},ticks=100,calls={n+2},sectors={n*56+3},copies={n+2},bytes={n*28672+1023}",
            f"TBMG,RAIL,i={i},select=1,sd=20,cache=1,arm=2,pi=10,join=2,restore=1",
            f"TBMG,MIX,i={i},exec={12 if i else 0},batches={b},packets={n},projects={(0,16256,768)[i]},drains={b},wb={i}"])
    calls = (150+48)*16+6
    return "\n".join(rows+["TBMG,IDS,prefill=7,input=7,next=12,setup=1,finish=2,total=303",
        f"TBMG,STATE,calls={calls},stages={calls},arms={calls},restores={calls},mode=0x5b060004,boot=0x03071240,quiesced=1,error=0",module["END"]])


class Receipt(unittest.TestCase):
    def test_dependent(self):
        self.assertEqual(validate(example())["ids"]["next"],12)
        for change in ("paired=1","projects=16256","exec=12","drains=48","input=7",
                       "lba=16136448","release=1","quiesced=1","wb=2","total=303"):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate(example().replace(change,change.split("=")[0]+"=0"))

    def test_absent(self):
        s = "TBMG,NO_CART,issued=0"
        self.assertEqual(validate(s,physical=False)["issued"],0)
        with self.assertRaises(ValueError):
            validate(s)

    def test_packed_only(self):
        s = example().replace("TBMG","TBMD").replace("tbmg28","tbmd28")
        for i,n in enumerate((0,2400,768)):
            s = s.replace(f"copies={n+2},bytes={n*28672+1023}", "copies=2,bytes=1023")
            s = s.replace(f"wb={i}\n",f"wb=0\nTBMD,LAND,i={i},packets={n}\n")
        self.assertEqual(validate(s,direct=True)["phases"][2]["direct_bytes"],22020096)
        for bad in (s.replace("LAND,i=2,packets=768","LAND,i=2,packets=767"),
                    s.replace("wb=0","wb=1"), s.replace("copies=2,","copies=3,")):
            with self.assertRaises(ValueError):
                validate(bad,direct=True)


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24

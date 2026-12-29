"""Exercise the guest register model and the actual per-band reporter."""
from pathlib import Path
import os
import subprocess
import unittest

from expert_list_receipt import END, NO_CART, validate

HERE=Path(__file__).resolve().parent


def sample(executable,delay=0):
    body=subprocess.check_output([str(executable),str(delay),"0"],text=True)
    return ("TBEL,READY,aux=5442454c\nTBEL,START,aux=5442454c\n"
            "TBEL,MEDIA,build=tbel29,lba=16136448,flags=7,c1=4,init=4,after=4,"
            "setup=1000,finish=2000,total=8000000\n"+body+
            f"TBEL,STATE,calls=96,stages=96,arms=96,restores=96,sectors=5376,boot={0x03071240},aux=1\n"
            +END+"\n")


class Expert(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        out=Path(os.environ.get("T64_TEST_DIR",HERE))
        cls.model=out/f"expert-list-model-{os.getpid()}"
        cls.addClassCleanup(cls.model.unlink,missing_ok=True)
        subprocess.run(["cc","-std=c11","-Wall","-Wextra","-Werror",
                        "-I",str(HERE.parent/"tinybrain"),"-I",str(HERE.parent/"tinybrain_packed_kernels"),
                        str(HERE/"expert_list_model.c"),"-o",str(cls.model)],check=True,
                       env=dict(os.environ,TMPDIR=str(out)))

    def test_paths(self):
        for delay,count in ((0,12),(8,4)):
            result=validate(sample(self.model,delay))
            for r in result["runs"]:
                self.assertEqual(sum(p["early"] for p in r["bands"]),count if r["arm"]==2 else 0)
        for fault in range(1,7):
            subprocess.run([str(self.model),"0",str(fault)],check=True)

    def test_negative(self):
        raw=sample(self.model)
        self.assertEqual(validate(NO_CART,physical=False)["issued"],0)
        for s in (END,NO_CART,"TBEL,FAIL,reason=1\n"+raw,raw+raw):
            with self.assertRaises(ValueError):
                validate(s)
        for a,b in (("READY","START"),("lba=16229772","lba=16229773"),("early=1","early=0"),
                    ("joined=16","joined=15"),("settle=234","settle=14"),("restores=96","restores=95"),
                    ("claim=11800","claim=1"),("slot=1","slot=0"),("head=4","head=5"),
                    ("bad=0","bad=1"),("words=6144","words=6143")):
            changed=raw.replace(a,b,1)
            self.assertNotEqual(raw,changed)
            with self.assertRaises(ValueError,msg=a):
                validate(changed)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1

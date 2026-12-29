"""Exercise the guest register model and the actual per-band reporter."""
from pathlib import Path
import os
import subprocess
import unittest

from expert_list_receipt import END, NO_CART, WRAP_END, validate

HERE=Path(__file__).resolve().parent


def sample(executable,delay=0,wrap=False):
    body=subprocess.check_output([str(executable),str(delay),"0"],text=True)
    if wrap:
        return ("TBW8,READY,aux=54425738\nTBW8,START,aux=54425738\n"
                "TBW8,MEDIA,build=tbw829,lba=16136448,flags=7,c1=4,init=4,after=4,"
                "setup=1000,finish=2000,total=8000000\n"+body+
                f"TBW8,STATE,calls=160,stages=160,arms=160,restores=160,sectors=8960,boot={0x03071240},aux=1\n"
                +WRAP_END+"\n")
    return ("TBEL,READY,aux=5442454c\nTBEL,START,aux=5442454c\n"
            "TBEL,MEDIA,build=tbel29,lba=16136448,flags=7,c1=4,init=4,after=4,"
            "setup=1000,finish=2000,total=8000000\n"+body+
            f"TBEL,STATE,calls=96,stages=96,arms=96,restores=96,sectors=5376,boot={0x03071240},aux=1\n"
            +END+"\n")


class Expert(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=cls.compile_model("list")
        cls.wrap=cls.compile_model("wrap","-DEL_WRAP")
        cls.roll=cls.compile_model("roll","-DEL_WRAP","-DEL_ROLL")

    @classmethod
    def compile_model(cls,name,*flags):
        out=Path(os.environ.get("T64_TEST_DIR",HERE))
        model=out/f"expert-{name}-model-{os.getpid()}"
        cls.addClassCleanup(model.unlink,missing_ok=True)
        subprocess.run(["cc","-std=c11","-Wall","-Wextra","-Werror",*flags,
                        "-I",str(HERE.parent/"tinybrain"),"-I",str(HERE.parent/"tinybrain_packed_kernels"),
                        str(HERE/"expert_list_model.c"),"-o",str(model)],check=True,
                       env=dict(os.environ,TMPDIR=str(out)))
        return model

    def test_rolling(self):
        for delay in (0,2,8):
            raw=sample(self.roll,delay,True).replace("TBW8","TBW4").replace(
                "tbw829","tbw429").replace("54425738","54425734")
            a,b=validate(raw,roll=True)["runs"]
            if delay==8:
                self.assertTrue(a["busy_refills"] and b["pending_refills"])
            old={}
            for run in (a,b):
                for p in run["bands"]:
                    slot=p["ring"]["slot"]
                    self.assertNotEqual(old.get(slot),p["lba"])
                    old[slot]=p["lba"]
            self.assertEqual(len(old),64)
        for fault in range(1,11):
            subprocess.run([str(self.roll),"0",str(fault)],check=True,stdout=subprocess.DEVNULL)
        for which in ("seq","slot","raw","before","post","cart"):
            row=next(s for s in raw.splitlines() if "ROLL,i=1,j=64," in s)
            field=next(x for x in row.split(",") if x.startswith(which+"="))
            with self.assertRaises(ValueError):
                validate(raw.replace(row,row.replace(field,which+"=9999")),roll=True)
        with self.assertRaises(ValueError):
            validate(raw,wrap=True)

    def test_wrap(self):
        for delay,count in ((0,60),(8,20)):
            result=validate(sample(self.wrap,delay,True),wrap=True)
            for i,r in enumerate(result["runs"]):
                self.assertEqual(r["service"]["hints"],40*i)
                bands=r["bands"]
                self.assertEqual(sum(p["early"] for p in bands),count)
                self.assertEqual(bands[63]["ring"]["raw"],0x80000000)
                self.assertEqual(bands[64]["ring"]["drained"],0x80000000)
                self.assertEqual(bands[64]["ring"]["slot"],0)
                for j in range(16):
                    self.assertNotEqual(bands[j]["lba"],bands[64+j]["lba"])
        for fault in range(1,9):
            subprocess.run([str(self.wrap),"0",str(fault)],check=True)

    def test_wrap_negative(self):
        raw=sample(self.wrap,wrap=True)
        no_cart="TBW8,NO_CART,issued=0"
        self.assertEqual(validate(no_cart,physical=False,wrap=True)["issued"],0)
        for s in (raw,no_cart,WRAP_END):
            with self.assertRaises(ValueError):
                validate(s,wrap=s!=raw)
        for a,b in (("hints=0","hints=40"),("hints=40","hints=39"),
                    ("seq=64,slot=0","seq=0,slot=0"),("seq=63,slot=63","seq=63,slot=0"),
                    ("j=64,lba=16229884","j=64,lba=16229772"),("head=64","head=0"),
                    ("seq=63,slot=63,raw=2147483648","seq=63,slot=63,raw=2147516416"),
                    ("seq=64,slot=0,raw=2281865220","seq=64,slot=0,raw=2147483652"),
                    ("post=0\n","post=64\n"),
                    ("drained=2147483648","drained=2147483649"),("sectors=8960","sectors=5376")):
            changed=raw.replace(a,b,1)
            self.assertTrue(changed!=raw,msg=a)
            with self.assertRaises(ValueError,msg=a):
                validate(changed,wrap=True)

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

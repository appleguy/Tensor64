"""Exercise the shared replay of V6B, including wrapped and censored events."""
import unittest

from scripts.test_q8_capture import runner


def sample(physical=True):
    rows = []

    def add(tag, **fields):
        rows.append("V6B,"+tag+","+",".join(f"{k}={v}" for k,v in fields.items()))

    mode = "image_c" if physical else "fallback"
    off,active = (0x5b000000,0x5b060000) if physical else (0,0)
    boot,tuned = 0x03071240,0x000f0028
    add("IMAGE",mode=mode,boot=boot,tuned=tuned,fast_raw=off,trace_raw=0x08000000 if physical else 0,ok=1)
    add("BOOT",build="v6bank27",memory=8388608,schema=1,cases=56)
    i = 0
    for shape,tiles,size in (("gate4",24,28416),("up4",24,28416),("dn4",16,18944),("dn6",16,26880)):
        add("PREP",shape=shape,repack=900000,act=900,setup=55)
        q6 = shape=="dn6"
        banks = "ssssssss" if q6 else "ssddddssddssssdd"
        arms = "iaaiaiia" if q6 else "iaaiiaaiaiiaaiia"
        for j,(bank,arm) in enumerate(zip(banks,arms)):
            dma = arm=="a"
            add("PROFILE",id=i,mode=mode,boot=boot,data=tuned if physical else boot,restored=boot,
                fast_on=active,fast_end=active,fast_off=off,window=20500,ok=1)
            add("CASE",id=i,shape=shape,bank=bank,arm=arm,warm=int(j>0),tiles=tiles,bytes=size if dma else 0,
                issue=100,work=20000,tail=110,total=20210)
            start = i*50000-50
            add("STAMP",id=i,start=start%2**32,work_start=start+100,prime_end=start+300,tail_start=start+19900,
                work_end=start+20100,end=start+20210)
            remaining = dma and j%2
            add("PI",id=i,len=40 if dma else 0,len_end=60 if dma else 0,first=int(dma),last=int(remaining),
                final=0,busy=int(dma),busy_lo=20121 if remaining else 71 if dma else 0,idle_hi=20190 if dma else 0)
            add("CHECK",id=i,raw=tiles*(8 if q6 else 16),logits=64,raw_bad=0,logit_bad=0,guard_bad=0,
                dmem_bad=0,input_bad=0,pi_bad=0,ok=1)
            i += 1
    add("END",mode=mode,cases=56,errors=0,restored=1)
    return ("\n".join(rows)+"\n").encode()


class BankPI(unittest.TestCase):
    fixture = "v6-bank-pi"

    def test_modes_and_wrap(self):
        self.assertEqual(runner.IMAGES[self.fixture][0],950272)
        for physical in (True,False):
            result = runner.logs.verify(self.fixture,sample(physical))
            self.assertEqual(result["timing_usable"],physical)
            cases = result["cases"]
            self.assertEqual(len(cases),56)
            self.assertEqual(len(result["profiles"]),56)
            self.assertEqual([c["id"] for c in cases if not c["warm"]],[0,16,32,48])
            self.assertEqual(cases[0]["stamp"]["work_start"],50)
            self.assertEqual(sum(c["bytes"] for c in cases),8*(28416*2+18944)+4*26880)
            for c in cases:
                self.assertEqual(c["work"],c["prime"]+c["body"]+c["drain"])
                self.assertEqual(c["total"],c["issue"]+c["work"]+c["tail"])

    def test_censored_short_pi(self):
        raw = sample().replace(b"first=1,last=1,final=0,busy=1,busy_lo=20121,idle_hi=20190",
                               b"first=0,last=0,final=0,busy=0,busy_lo=0,idle_hi=90",1)
        c = runner.logs.verify(self.fixture,raw)["cases"][1]
        self.assertEqual(c["pi"]["busy"],0)
        self.assertEqual(c["bytes"],28416)

    def test_bad_samples(self):
        good = sample()
        for a,b in ((b"schema=1",b"schema=2"),(b"v6bank27",b"v6cnt27"),
                    (b"shape=up4",b"shape=gate4"),(b"repack=900000",b"repack=0"),
                    (b"PROFILE,id=1,",b"PROFILE,id=0,"),(b"window=20500",b"window=20210"),
                    (b"fast_end=1527119872",b"fast_end=0"),(b"ok=1\nV6B,CASE",b"ok=0\nV6B,CASE"),
                    (b"bank=d",b"bank=s"),(b"arm=a",b"arm=i"),(b"warm=0",b"warm=1"),(b"warm=1",b"warm=0"),
                    (b"tiles=24",b"tiles=16"),(b"bytes=28416",b"bytes=27648"),(b"bytes=26880",b"bytes=0"),
                    (b"total=20210",b"total=20209"),(b"work=20000",b"work=19999"),
                    (b"STAMP,id=0",b"STAMP,id=1"),(b"work_start=50,",b"work_start=55,"),
                    (b"prime_end=250,",b"prime_end=49,"),(b"tail_start=19850,",b"tail_start=20050,"),
                    (b"work_end=20050,",b"work_end=20051,"),(b"end=20160",b"end=20159"),
                    (b"PI,id=0",b"PI,id=1"),(b"len=0,",b"len=1,"),(b"len_end=60",b"len_end=120"),
                    (b"busy_lo=20121",b"busy_lo=20099"),(b"idle_hi=20190",b"idle_hi=20211"),
                    (b"first=1",b"first=5"),(b"final=0",b"final=1"),(b"busy=1",b"busy=0"),
                    (b"last=0,final=0",b"last=0,final=8"),
                    (b"raw=384",b"raw=256"),(b"raw=128",b"raw=256"),(b"logits=64",b"logits=128"),
                    (b"CHECK,id=55",b"CHECK,id=54"),(b"errors=0",b"errors=1"),(b"restored=1\n",b"restored=0\n")):
            with self.subTest(field=a):
                self.assertIn(a,good)
                with self.assertRaises(ValueError):
                    runner.logs.verify(self.fixture,good.replace(a,b,1))
        for field in ("raw","logit","guard","dmem","input","pi"):
            key = (field+"_bad=").encode()
            with self.subTest(field=field),self.assertRaises(ValueError):
                runner.logs.verify(self.fixture,good.replace(key+b"0",key+b"1",1))


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.35

"""Exercise packet issue, in-flight and completion evidence in both modes."""
import unittest

from scripts.test_q8_capture import runner
import v6_consumer_pi_log as v


def sample(physical=True, *, count_probe=False):
    mode = "image_c" if physical else "fallback"
    lines = [v.COUNT_BOOT,v.COUNT_PLAN] if count_probe else [v.BOOT,v.PLAN]
    def add(tag, **values):
        lines.append("V6P,"+tag+","+",".join(f"{k}={val}" for k,val in values.items()))
    boot = 0x03071240
    fast = 0x5b060000 if physical else 0
    off = 0x5b000000 if physical else 0
    add("IMAGE",mode=mode,boot=boot,tuned=0xf0028,fast_raw=off,
        trace_raw=0x08000000 if physical else 0,ok=1)
    i = 0
    for name,(size,digest) in v.SHAPES.items():
        prep,case,check = v.dimensions(name)
        del prep["matrices"],check["errors"]
        add("PREP",**prep,repack=606,act=87,setup=69)
        add("PROFILE",shape=name,mode=mode,boot=boot,data=0xf0028 if physical else boot,
            restored=boot,fast_on=fast,fast_end=fast,fast_off=off,enter=78,leave=80,ok=1)
        for arm in ("iaaiaiia" if count_probe else "iaai"):
            a = int(arm=="a")
            held = int(a and i%4==1)
            warm = {"warm":int(i%8==0)} if count_probe else {}
            add("CASE",id=i,**case,arm=arm,bytes=a*size,issue=56,work=12345,
                act=5,drain=76,tail=189,total=12590,**warm)
            if count_probe:
                start = i*50000-32  # The first case wraps during issue.
                add("STAMP",id=i,start=start%2**32,work_start=start+56,
                    tail_start=start+12401,end=start+12590)
            add("PI",id=i,len=10*a,end=16*a,first=a,last=held,final=0,
                busy=a,busy_lo=12419 if held else a*20,idle_hi=12511*a)
            add("CHECK",id=i,**check,words=16384,bad=0,before=0,after=0,digest=digest if a else v.IDLE)
            i+=1
    if count_probe:
        add("COUNT_CPU",prid="0x00000b22")
        for n in (0,1,2,4):
            add("COUNT",nops=n,samples=128,minus1=5,equal=118,plus1=3,other=2)
        lines.append(v.COUNT_END if physical else v.COUNT_FALLBACK)
    else:
        lines.append(v.END if physical else v.FALLBACK)
    return ("\n".join(lines)+"\n").encode()


class ConsumerPI(unittest.TestCase):
    def test_count_probe_modes_wrap_and_frequency_retention(self):
        for physical in (False,True):
            r = runner.logs.verify("v6-consumer-count",sample(physical,count_probe=True))
            self.assertEqual(len(r["cases"]),32)
            self.assertEqual([c["id"] for c in r["cases"] if c["warm"]],[0,8,16,24])
            self.assertEqual("".join(c["arm"] for c in r["cases"]),"iaaiaiia"*4)
            self.assertEqual(r["cases"][0]["stamp"]["work_start"],24)
            self.assertEqual(sum(c["unassigned"] for c in r["cases"]),0)
            self.assertEqual(r["count_cpu"],dict(prid=0xb22))
            self.assertEqual([p["nops"] for p in r["count"]],[0,1,2,4])
            self.assertEqual(r["count"][0]["other"],2)
            self.assertEqual(r["timing_usable"],physical)
        self.assertEqual(runner.IMAGES["v6-consumer-count"][0],606208)
        self.assertNotEqual(runner.IMAGES["v6-consumer-count"],runner.IMAGES["v6-consumer-pi"])

    def test_count_probe_reject(self):
        good = sample(count_probe=True)
        for a,b in [(b"v6cnt27",b"v6pi27"),(b"iaaiaiia",b"iaaiiaai"),
                    (b"warm=1",b"warm=0"),(b"warm=0",b"warm=1"),
                    (b"STAMP,id=0",b"STAMP,id=1"),(b"STAMP,",b"STAMP2,"),
                    (b"start=4294967264",b"start=4294967263"),
                    (b"start=4294967264",b"start=0xffffffe0"),
                    (b"work_start=24",b"work_start=25"),(b"tail_start=12369",b"tail_start=12370"),
                    (b"end=12558",b"end=12559"),(b"end=12558",b"end=4294967296"),
                    (b"total=12590",b"total=12591"),(b"work=12345",b"work=12346"),
                    (b"COUNT_CPU",b"CPU"),(b"prid=0x00000b22",b"prid=0xb22"),
                    (b"nops=4",b"nops=3"),(b"samples=128",b"samples=127"),
                    (b"minus1=5",b"minus1=6"),(b"other=2",b"other=1"),
                    (b"after=0",b"after=1"),(b"final=0",b"final=4")]:
            self.assertIn(a,good)
            with self.subTest(field=a),self.assertRaises(ValueError):
                runner.logs.verify("v6-consumer-count",good.replace(a,b,1))

    def test_probe_separate_from_prior_rejection(self):
        probe = sample(count_probe=True)
        for key,raw in (("v6-consumer-count",sample()),("v6-consumer-pi",probe)):
            with self.assertRaises(ValueError):
                runner.logs.verify(key,raw)
        with self.assertRaises(ValueError):
            v.verify(probe.decode().splitlines(),diagnostic=True,count_probe=True)
        rejected = sample().replace(b"total=12590",b"total=12591",1)
        with self.assertRaisesRegex(ValueError,"wrong consumer accounting or identity"):
            runner.logs.verify("v6-consumer-pi",rejected)
        diag = v.verify(rejected.decode().splitlines(),diagnostic=True)
        self.assertFalse(diag["timing_usable"])
        self.assertEqual(diag["cases"][0]["unassigned"],1)

    def test_all(self):
        for physical in (True,False):
            r = runner.logs.verify("v6-consumer-pi",sample(physical))
            self.assertEqual(len(r["cases"]),16)
            self.assertEqual(r["timing_usable"],physical)
            self.assertEqual(r["cases"][1]["in"],29232)
        self.assertIn("v6-consumer-pi",runner.IMAGES)

    def test_reject(self):
        good = sample()
        for a,b in [(b"v6pi27",b"old"),(b"end=16",b"end=78"),(b"busy_lo=12419",b"busy_lo=40000"),
                    (b"arm=a",b"arm=i"),(b"after=0",b"after=1"),(b"bad=0",b"bad=1"),
                    (b"words=16384",b"words=16"),(b"work=12345",b"work=12145"),
                    (b"final=0",b"final=4"),(b"last=1",b"last=0"),(b"leave=80",b"leave=0"),
                    (b"first=0",b"first=1"),(b"raw=384",b"raw=32"),(b"bytes=28416",b"bytes=65536"),
                    (b"restored=",b"other="),(b"busy=1",b"busy=0")]:
            self.assertIn(a,good)
            with self.subTest(field=a),self.assertRaises(ValueError):
                runner.logs.verify("v6-consumer-pi",good.replace(a,b,1))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24

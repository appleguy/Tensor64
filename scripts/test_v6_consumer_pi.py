"""Exercise packet issue, in-flight and completion evidence in both modes."""
import unittest

from scripts.test_q8_capture import runner
import v6_consumer_pi_log as v


def sample(physical=True):
    mode = "image_c" if physical else "fallback"
    lines = [v.BOOT,v.PLAN]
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
        for arm in "iaai":
            a = int(arm=="a")
            held = int(a and i%4==1)
            add("CASE",id=i,**case,arm=arm,bytes=a*size,issue=56,work=12345,
                act=5,drain=76,tail=189,total=12590)
            add("PI",id=i,len=10*a,end=16*a,first=a,last=held,final=0,
                busy=a,busy_lo=12419 if held else a*20,idle_hi=12511*a)
            add("CHECK",id=i,**check,words=16384,bad=0,before=0,after=0,digest=digest if a else v.IDLE)
            i+=1
    return ("\n".join(lines+[v.END if physical else v.FALLBACK])+"\n").encode()


class ConsumerPI(unittest.TestCase):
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

"""Synthetic TBJT wire cases for natural stop, cap and corrupted observations."""
import unittest

from joint_trace_receipt import validate
from test_joint_attention_receipt import sample as attention


def base(tokens):
    return attention(tokens,active=True).replace("TBJA,", "TBJT,").replace("tbja29", "tbjt29")


def sample(tokens=(31928,21661,25,7)):
    rows = base(tokens).splitlines()
    if len(tokens) < 3:
        return "\n".join(rows)
    def log(name, **values):
        rows.insert(-3, "TBJT,"+name+",i=3,"+",".join(f"{k}={v}" for k,v in values.items()))
    for r,c in enumerate((72,24,24,72,384,384,576,154,2)):
        for sl in ((2,) if r==8 else (0,1) if r<4 or r==7 else (0,)):
            size = c*28672
            if r==2: size=c*52224
            if r==6: size=c*23040
            if r==7: size=c*65536-sl*19968
            if r==8: size=1536
            log("TCACHE",role=r,slot=sl,calls=c,bytes=size,ticks=int(r==8))
    first = len(rows)
    def event(kind, key, a=0, b=0, size=0, done=0):
        r,l,j,s = key
        log("TRACE", kind=kind,role=r,layer=l,job=j,part=0,slot=s,bytes=size,start=a,end=b,done=done)
    start = 0
    for op, wall in enumerate((61,1,1,1,1,30,1,1,1,1,1)):
        event("OP",(op,-1,0,3),start,start+wall)
        start += wall
    for key in ([(r,0,0,0) for r in range(7)] + [(6,1,0,0),(7,-1,7,1)]
                + [(r,0,1,1) for r in range(4)] + [(7,-1,8,0)]):
        size=(28672,28672,52224,28672,28672,28672,18944 if key[1] else 27136,65536)[key[0]]
        for kind in ("CACHE_WBINV","CPU_ISSUE","PI_ISSUE_TO_OBSERVED_IDLE","CPU_PI_WAIT"):
            event(kind,key,size=size)
        if key[2] in (0,7):
            event("SP_LAUNCH_TO_OBSERVED_HALT",key,done=1)
            event("CPU_SP_WAIT",key,done=1)
            if key[2]==7: event("HEAD_SCAN",key)
            event("PROJECT",key)
    log("TMETA",hz=46875000,rows=len(rows)-first,drop=0,probe=7,reps=64)
    return "\n".join(rows)


class TestTrace(unittest.TestCase):
    def test_stop_and_cap(self):
        for ids in ((7,),(4,1),(4,6,7),(4,6,5,7),(4,6,5,3)):
            result = validate(sample(ids))
            self.assertEqual("trace" in result["phases"][-1 if len(ids)<3 else 3], len(ids)>=3)

    def test_malformed(self):
        raw=sample()
        for old,new in (("drop=0","drop=1"), ("slot=0,calls=72","slot=0,calls=73"),
                        ("kind=CPU_SP_WAIT","kind=CPU_DMA_WAIT"), ("end=61","end=62"),
                        ("end=61","end=4294967295"), ("kind=HEAD_SCAN","kind=PROJECT"),
                        ("kind=CPU_ISSUE","kind=CPU_FOLD"), ("tbjt29","tbja29")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                validate(raw.replace(old,new,1))
        with self.assertRaises(ValueError):
            validate(base((4,6,7)))


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79

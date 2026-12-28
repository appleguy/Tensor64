"""Exercise matched Q6 readout joins, page cuts, endpoint wrap and restore."""
import unittest

from scripts.test_q8_capture import runner
import v6_head_stream_log as v


def sample(physical=True, *, bounded=False, scales=False, dual=False):
    rows = []

    def add(tag, **values):
        rows.append("V6H,"+tag+","+",".join(f"{k}={x}" for k,x in values.items()))

    mode = "image_c" if physical else "fallback"
    boot = 0x03071240
    off, active = (0x5b000000,0x5b060000) if physical else (0,0)
    data = 0xf0028 if physical else boot
    add("IMAGE",mode=mode,boot=boot,tuned=0xf0028,fast_raw=off,
        trace_raw=0x08000000 if physical else 0,ok=1)
    scales = scales or dual
    bounded = bounded or scales
    schema = 4 if dual else 3 if scales else 2 if bounded else 1
    add("HEAD",schema=schema,rows=1664,tail_rows=72,cart="0x100a0000",dram0="0x600040",
        dram1="0x620040",boot=boot,fast=data)
    profile = dict(mode=mode,boot=boot,data=data,restored=boot,fast_on=active,
                   fast_end=active,fast_off=off)
    if not bounded:
        add("PROFILE",**profile,ok=1)
    if dual:
        add("INIT",setup=900,guard=40)
    if scales:
        add("CLAIM",start=4294967280,end=44,count=60,bytes=161536)
    arms = "bbbbbbbbttttcccc" if dual else "aabbbbaabbaaaabbtttt" if scales else "abbabaabtt"
    for i,arm in enumerate(arms):
        nb,n,commands = dict(a=(13,128,28),b=(16,104,16),t=(1,72,1),c=(1,104,1))[arm]
        start = 100000*i-42
        total = 2000*nb+120*commands+500
        if bounded:
            add("PROFILE",scope="case",id=i,**profile,window=total+200,ok=1)
        add("CASE",id=i,arm=arm,rows=nb*n,bands=nb,bytes=nb*n*630,cmds=commands,prep=400,
            pi_open=20*commands,pi_join=100*commands,work=1800*nb,act=25*nb,drain=7*nb,
            select=200*nb,total=total,start=start%2**32,end=start+total)
        if scales:
            policy = "scales" if dual else ("whole","scales","scales","whole")[i%4]
            rows[-1] += ",policy="+policy
            if dual:
                active = int("0110100101100110"[i])
                rows[-1] += ",sp="+("dual" if active else "single")
            lines = dict(a=624,b=624,t=27,c=39)[arm] if policy=="scales" else (2835 if arm=="t" else 65520)
            add("CACHE",id=i,lines=lines,cache_count=nb*5)
        if dual:
            add("SP",id=i,seed=60*nb,wait=9*nb*active,drain=7*nb,wait_valid=active,running=nb*active)
            add("GUARD",id=i,bad=0)
        for b in sorted({0,nb-1} | ({1} if nb>1 else set())):
            p = v.layout(arm,b)
            add("BAND",id=i,**p,join=100*p["cmds"],work=1800,act=25,drain=7,select=200,
                wait0=100,sync=120*(p["cmds"]-1))
        argmax,bits = {"t":(31977,"0x44aa8291"),"c":(88,"0x44950cfa")}.get(arm,(1056,"0x44ee40c5"))
        add("CHECK",id=i,raw_bad=0,logit_bad=0,guard_bad=0,len_bad=0,argmax=argmax,logit_bits=bits,ok=1)
    if bounded:
        for i in range(30):
            add("PROFILE",scope="transport",id=i,**profile,window=300+i,ok=1)
    add("TRANSPORT",bytes=2142000,bad=0)
    if scales:
        add("ALIAS",tiles=1275,changed=1274,bad=0)
        if dual:
            rows.append(v.DUAL_END if physical else v.DUAL_FALLBACK)
        else:
            rows.append(v.SCALES_END if physical else v.SCALES_FALLBACK)
    else:
        rows.append(v.END if physical else v.FALLBACK)
    return ("\n".join(rows)+"\n").encode()


class Head(unittest.TestCase):
    fixture = "v6-head-stream"

    def test_layout(self):
        self.assertEqual(v.layout("a",1)["len0"],50432)
        self.assertEqual(v.layout("b",1)["src"],0x101afff0)
        self.assertEqual(v.layout("b",15)["src"],0x1028fff0)
        self.assertEqual(v.layout("t",0),dict(b=0,src=0x102afff0,dst=0x620040,
                                               bytes=45360,cmds=1,len0=45360,pre=0))
        self.assertEqual(sum(v.layout("a",i)["cmds"] for i in range(13)),28)

    def test_samples(self):
        for physical in (True,False):
            result = runner.logs.verify(self.fixture,sample(physical))
            self.assertEqual(result["timing_usable"],physical)
            self.assertEqual([c["residual"] for c in result["cases"]],[100]*10)
            self.assertEqual(result["cases"][0]["end"],29818)
            self.assertEqual(result["cases"][8]["check"]["argmax"],31977)
            self.assertEqual(len(result["cases"][8]["samples"]),1)

    def test_reject(self):
        good = sample()
        for a,b in ((b"schema=1",b"schema=2"),(b"dram1=0x620040",b"dram1=0x600040"),
                    (b"fast_end=",b"fast_bad="),(b"fast_off=",b"fast_off=0,bad="),
                    (b"arm=b",b"arm=a"),(b"rows=72,",b"rows=70,"),(b"cmds=28",b"cmds=26"),
                    (b"pi_join=2800",b"pi_join=150"),(b"work=23400",b"work=24500"),
                    (b"start=4294967254",b"start=4294967255"),(b"end=29818",b"end=29819"),
                    (b"len0=50432",b"len0=65536"),(b"pre=1",b"pre=0"),
                    (b"sync=120",b"sync=0"),(b"sync=0",b"sync=10"),
                    (b"wait0=100",b"wait0=300"),(b"drain=7,",b"drain=2000,"),
                    (b"raw_bad=0",b"raw_bad=1"),(b"guard_bad=0",b"guard_bad=1"),
                    (b"len_bad=0",b"len_bad=1"),(b"logit_bits=0x44aa8291",b"logit_bits=0x44aa8290"),
                    (b"argmax=1056",b"argmax=1057"),(b"bytes=2142000",b"bytes=2141999"),
                    (b"restored=1\n",b"restored=0\n")):
            with self.subTest(field=a):
                self.assertIn(a,good)
                with self.assertRaises(ValueError):
                    runner.logs.verify(self.fixture,good.replace(a,b,1))
        with self.assertRaises(ValueError):
            runner.logs.verify(self.fixture,good.replace(v.END.encode(),v.FALLBACK.encode()))


class BoundedHead(unittest.TestCase):
    fixture = "v6-head-bounded"

    def test_scopes(self):
        for physical in (True,False):
            result = runner.logs.verify(self.fixture,sample(physical,bounded=True))
            self.assertEqual(result["timing_usable"],physical)
            self.assertNotIn("profile",result)
            self.assertEqual([(p["scope"],p["id"]) for p in result["profiles"]],
                             [("case",i) for i in range(10)]+[("transport",i) for i in range(30)])
            self.assertEqual([p["window"]-c["total"] for p,c in
                              zip(result["profiles"],result["cases"])],[200]*10)
            self.assertEqual(result["cases"],runner.logs.verify(Head.fixture,sample(physical))["cases"])

    def test_schema_is_bound_to_target(self):
        for fixture,bounded in ((self.fixture,False),(Head.fixture,True)):
            data = sample(bounded=bounded)
            for original in (True,False):
                if not original:
                    data = data.replace(b"schema=2",b"schema=1") if bounded else data.replace(b"schema=1",b"schema=2")
                with self.assertRaises(ValueError):
                    runner.logs.verify(fixture,data)

    def test_profile_errors(self):
        good = sample(bounded=True)
        for a,b in ((b"scope=case,id=8,",b"scope=case,id=9,"),
                    (b"scope=case,id=9,",b"scope=transport,id=9,"),
                    (b"scope=transport,id=29,",b"scope=transport,id=28,"),
                    (b"window=30060",b"window=29860"),
                    (b"window=301,",b"window=0,"),(b"window=328,",b"window=2147483648,"),
                    (b"window=329,ok=1",b"window=329,ok=0"),
                    (b"window=329,ok=1",b"window=329,window=329,ok=1"),
                    (b"restored=1\n",b"restored=0\n")):
            with self.subTest(field=a):
                self.assertIn(a,good)
                with self.assertRaises(ValueError):
                    runner.logs.verify(self.fixture,good.replace(a,b,1))
        lines = good.splitlines(keepends=True)
        for idx in (2, -3):
            p = lines[idx]
            self.assertTrue(p.startswith(b"V6H,PROFILE,"))
            for key,x in ((b"mode",b"fallback"),(b"boot",b"0"),(b"data",b"0"),(b"restored",b"0"),
                          (b"fast_on",b"0"),(b"fast_end",b"0x5b000000"),(b"fast_off",b"0x5b060000")):
                prefix,_,tail = p.partition(key+b"=")
                broken = prefix+key+b"="+x+b","+tail.partition(b",")[2]
                with self.subTest(field=key,index=idx),self.assertRaises(ValueError):
                    runner.logs.verify(self.fixture,good.replace(p,broken))
            for replacement in (b"",p+p):
                with self.assertRaises(ValueError):
                    runner.logs.verify(self.fixture,good.replace(p,replacement))


class ScaleHead(unittest.TestCase):
    fixture = "v6-head-scales"

    def test_scales(self):
        for physical in (True,False):
            result = runner.logs.verify(self.fixture,sample(physical,scales=True))
            self.assertEqual(result["timing_usable"],physical)
            self.assertEqual(result["claim"]["count"],60)
            self.assertEqual(result["alias"],dict(tiles=1275,changed=1274,bad=0))
            self.assertEqual(len(result["profiles"]),50)
            cases = result["cases"]
            self.assertEqual(len(cases),20)
            self.assertEqual([c["policy"] for c in cases],["whole","scales","scales","whole"]*5)
            self.assertEqual([c["cache"]["lines"] for c in cases[:4]],[65520,624,624,65520])
            self.assertEqual([c["cache"]["lines"] for c in cases[-4:]],[2835,27,27,2835])
            self.assertEqual([c["residual"] for c in cases],[100]*20)

    def test_cache_fence(self):
        good = sample(scales=True)
        for a,b in ((b"schema=3",b"schema=2"),(b"end=44,count=60",b"end=45,count=60"),
                    (b"bytes=161536",b"bytes=161280"),(b"policy=whole",b"policy=scales"),
                    (b"policy=scales",b"policy=whole"),(b"CACHE,id=1,",b"CACHE,id=0,"),
                    (b"lines=65520,",b"lines=624,"),(b"lines=27,",b"lines=0,"),
                    (b"cache_count=65",b"cache_count=0"),(b"cache_count=65",b"cache_count=560"),
                    (b"cache_count=65",b"cache_count=550"),(b"changed=1274",b"changed=0"),
                    (b"changed=1274",b"changed=1276"),(b"tiles=1275",b"tiles=1276"),
                    (b"changed=1274,bad=0",b"changed=1274,bad=1"),
                    (b"cases=20,",b"cases=10,")):
            with self.subTest(field=a,mutation=b):
                self.assertIn(a,good)
                with self.assertRaises(ValueError):
                    runner.logs.verify(self.fixture,good.replace(a,b,1))
        for tag in (b"CLAIM",b"CACHE",b"ALIAS"):
            row = next(r for r in good.splitlines(keepends=True) if r.startswith(b"V6H,"+tag+b","))
            for replacement in (b"",row+row):
                with self.assertRaises(ValueError):
                    runner.logs.verify(self.fixture,good.replace(row,replacement))
        with self.assertRaises(ValueError):
            runner.logs.verify(BoundedHead.fixture,good)
        with self.assertRaises(ValueError):
            runner.logs.verify(self.fixture,sample(bounded=True))


class DualHead(unittest.TestCase):
    fixture = "v6-head-dual"

    def test_profiles(self):
        for physical in (True,False):
            result = runner.logs.verify(self.fixture,sample(physical,dual=True))
            self.assertEqual(result["timing_usable"],physical)
            self.assertEqual(result["init"],dict(setup=900,guard=40))
            cases = result["cases"]
            self.assertEqual([c["arm"] for c in cases],["b"]*8+["t"]*4+["c"]*4)
            abba = ["single","dual","dual","single"]
            self.assertEqual([c["sp"] for c in cases],abba+["dual","single","single","dual"]+abba*2)
            self.assertEqual([c["cache"]["lines"] for c in cases],[624]*8+[27]*4+[39]*4)
            self.assertEqual([c["sp_time"]["drain"] for c in cases],[c["drain"] for c in cases])
            self.assertEqual([c["sp_time"]["wait_valid"] for c in cases],[int(c["sp"]=="dual") for c in cases])
            self.assertEqual([c["residual"] for c in cases],[100]*16)
            self.assertEqual(len(result["profiles"]),46)
            self.assertEqual(v.layout("c",0),v.layout("b",0))

    def test_invalid_dual(self):
        good = sample(dual=True)
        for a,b in ((b"schema=4",b"schema=3"),(b"policy=scales",b"policy=whole"),
                    (b"sp=single",b"sp=dual"),(b"sp=dual",b"sp=single"),
                    (b"setup=900",b"setup=0"),(b"guard=40",b"guard=0"),
                    (b"seed=960",b"seed=0"),(b"seed=960",b"seed=28700"),
                    (b"wait=0,drain=112",b"wait=1,drain=112"),
                    (b"wait=144,drain=112",b"wait=144,drain=113"),
                    (b"wait_valid=1",b"wait_valid=0"),(b"running=0",b"running=1"),
                    (b"running=16",b"running=1249"),(b"running=1\n",b"running=55\n"),
                    (b"SP,id=0",b"SP,id=1"),(b"GUARD,id=1,bad=0",b"GUARD,id=1,bad=1"),
                    (b"GUARD,id=0",b"GUARD,id=1"),(b"cases=16,",b"cases=20,"),
                    (b"arm=c",b"arm=b"),(b"lines=39",b"lines=38"),
                    (b"argmax=88",b"argmax=1056"),(b"logit_bits=0x44950cfa",b"logit_bits=0x44ee40c5")):
            with self.subTest(field=a):
                self.assertIn(a,good)
                with self.assertRaises(ValueError):
                    runner.logs.verify(self.fixture,good.replace(a,b,1))
        for tag in (b"INIT",b"SP",b"GUARD"):
            row = next(r for r in good.splitlines(keepends=True) if r.startswith(b"V6H,"+tag+b","))
            for replacement in (b"",row+row):
                with self.assertRaises(ValueError):
                    runner.logs.verify(self.fixture,good.replace(row,replacement))
        with self.assertRaises(ValueError):
            runner.logs.verify(ScaleHead.fixture,good)
        with self.assertRaises(ValueError):
            runner.logs.verify(self.fixture,sample(scales=True))


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.16/.22/.23/.30

"""Exercise matched Q6 readout joins, page cuts, endpoint wrap and restore."""
import unittest

from scripts.test_q8_capture import runner
import v6_head_stream_log as v


def sample(physical=True):
    rows = []

    def add(tag, **values):
        rows.append("V6H,"+tag+","+",".join(f"{k}={x}" for k,x in values.items()))

    mode = "image_c" if physical else "fallback"
    boot = 0x03071240
    off, active = (0x5b000000,0x5b060000) if physical else (0,0)
    data = 0xf0028 if physical else boot
    add("IMAGE",mode=mode,boot=boot,tuned=0xf0028,fast_raw=off,
        trace_raw=0x08000000 if physical else 0,ok=1)
    add("HEAD",schema=1,rows=1664,tail_rows=72,cart="0x100a0000",dram0="0x600040",
        dram1="0x620040",boot=boot,fast=data)
    add("PROFILE",mode=mode,boot=boot,data=data,restored=boot,fast_on=active,
        fast_end=active,fast_off=off,ok=1)
    for i,arm in enumerate("abbabaabtt"):
        nb,n,commands = dict(a=(13,128,28),b=(16,104,16),t=(1,72,1))[arm]
        start = 100000*i-42
        total = 2000*nb+120*commands+500
        add("CASE",id=i,arm=arm,rows=nb*n,bands=nb,bytes=nb*n*630,cmds=commands,prep=400,
            pi_open=20*commands,pi_join=100*commands,work=1800*nb,act=25*nb,drain=7*nb,
            select=200*nb,total=total,start=start%2**32,end=start+total)
        for b in sorted({0,nb-1} | ({1} if nb>1 else set())):
            p = v.layout(arm,b)
            add("BAND",id=i,**p,join=100*p["cmds"],work=1800,act=25,drain=7,select=200,
                wait0=100,sync=120*(p["cmds"]-1))
        add("CHECK",id=i,raw_bad=0,logit_bad=0,guard_bad=0,len_bad=0,
            argmax=31977 if arm=="t" else 1056,logit_bits="0x44aa8291" if arm=="t" else "0x44ee40c5",ok=1)
    add("TRANSPORT",bytes=2142000,bad=0)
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


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.16

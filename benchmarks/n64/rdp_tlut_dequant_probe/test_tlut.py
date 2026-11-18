#!/usr/bin/env python3
"""Host test: log parser, traffic arithmetic, and the combiner oracle used in main.c comb_expect()."""
import tlut_table as t

LINE = ("T64TLUT,RUN,mode=copy,fmt=ci4,texels=16384,ticks_r1=1,ticks_r5=5,ticks_per_pass=1,out_kBps=200000,ktexel_s=100000,"
        "rdram_rd_bytes=8192,rdram_wr_bytes=32768,mismatch=0,xor=0x0000,max_chan_err=0,out0=00000000,want0=00000000")


def comb(c5):  # 5-bit channel through 8-bit expand, x0x80 combiner multiply, 5-bit write
    c8 = (c5 << 3) | (c5 >> 2)
    return ((c8 * 0x80 + 0x80) >> 8) >> 3


r = t.parse(LINE)[0]
assert r["exact"] and abs(r["rdram_B_per_w"] - 4.5) < 1e-9 and r["mtexel_s"] == 100.0
assert [comb(c) for c in (0, 1, 16, 31)] == [0, 0, 8, 16]
assert abs(t.RSP_WEIGHTS_PER_S / 1e6 - 120.66) < 0.01
print("test_tlut ok")

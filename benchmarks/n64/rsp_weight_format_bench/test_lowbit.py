#!/usr/bin/env python3
"""Host test for the low-bit variants: decode algebra the kernels rely on, MPEG oracle vs an Ares dump, Tick anchor."""
import random

import lowbit_table as t

# Ares run 2026-11-18T01:11Z of this ROM (MPEG section only).
ARES_MPEG = """
T64BENCH,MPEGTIME,ops_per_loop=128,ticks_per_loop_x1000=101958,rsp_cyc_per_loop_x1000=135944
T64BENCH,MPEGIN,reg=v01,val=7fff800004d2fb2e0025ffdb4000ffff
T64BENCH,MPEGIN,reg=v02,val=7fff7ffffdfbfdfb0010001080000003
T64BENCH,MPEGIN,reg=v03,val=ffff0002c0003fffffdb006400008001
T64BENCH,MPEG,case=vmulq,vd=7ff0800080007ff00120fee080000000,hi=3fffc000fff600090000ffffe0000000,md=0001801f4405bc1a0250fdcf001f001c,lo=00000000000000000000000000000000
T64BENCH,MPEG,case=vmacq,vd=7ff0800080007ff00110fef080000000,hi=3ffec000fff600090000ffffe0000000,md=ffe1803f4425bbfa0230fdef003f001c,lo=00000000000000000000000000000000
T64BENCH,MPEG,case=vrndp,vd=ffff0002c0003ffeffdb0064ffff8001,hi=ffff0000ffff0000ffff0000ffffffff,md=ffff0002c0003ffeffdb0064ffff8001,lo=00007fff0000fdfb0000001080000000
T64BENCH,MPEG,case=vrndn,vd=ffff0002bfff3fffffdb006400008001,hi=ffff0000ffff0000ffff00000000ffff,md=ffff0002bfff3fffffdb006400008001,lo=7fff0000fdfb00000010000000000003
T64BENCH,MPEG,case=vrndp16,vd=ffff7fffc0003dfaffdb007480008001,hi=ffff0000ffff0000ffff0000ffffffff,md=ffff8001c0003dfaffdb007480008001,lo=00000000000000000000000000000000
T64BENCH,MPEG,case=vrndn16,vd=7ffe0002bdfb3fffffeb006400008004,hi=00000000ffff0000ffff00000000ffff,md=7ffe0002bdfb3fffffeb006400008004,lo=00000000000000000000000000000000
"""


def test_t5_magic():
    # vmudl(q, m_k) = (q * m_k) >> 16 must equal q // 3^k for every byte value a 5-trit group can take
    for k, m in enumerate((21846, 7282, 2428, 810), 1):
        for q in range(243):
            assert (q * m) >> 16 == q // 3 ** k, (k, q)


def test_inplace_fold():
    # w2_xd / w4_xd: luv lane = b << 7, prefix masks keep fields in place, x folded by main.c xsrc()
    rng = random.Random(5)
    for bits, n, masks, sh in ((2, 4, (0x7E00, 0x7800, 0x6000), 13), (4, 2, (0x7800,), 11)):
        R = 1 << bits
        for _ in range(2000):
            c = [rng.randrange(R) for _ in range(n)]
            x = [rng.randrange(-256, 256) for _ in range(n)]
            xf = [x[j] * R ** (n - 1 - j) - (x[j - 1] * R ** (n - j) if j else 0) for j in range(n)]
            assert all(-32768 <= v < 32768 for v in xf)
            L = sum(cj << (bits * j) for j, cj in enumerate(c)) << 7
            acc = L * xf[0] + sum((L & masks[j - 1]) * xf[j] for j in range(1, n))
            assert acc == (1 << sh) * sum(a * b for a, b in zip(c, x))


def test_mpeg_oracle():
    log = t.parse(ARES_MPEG)
    assert set(t.mpeg_check(log).values()) == {"match"}
    assert 0.5 < log["mpeg_time"] < 4


def test_tick_anchor():
    g = t.falcon()
    assert abs(t.qdc.token_row(g, "w4_g32_rsp")["token_ms_overlap"] - 3725.4) < 0.5
    assert t.tick_ms(g, "t5_bat", 0.36)["token_ms_overlap"] < t.tick_ms(g, "w4_bat", 0.40)["token_ms_overlap"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("test_lowbit ok")

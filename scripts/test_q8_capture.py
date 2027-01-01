"""CPU-only Q8 capture tests. No console modules or device handles."""

from collections import deque
import contextlib
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_q8_capture as runner  # noqa: E402
import run_q8_mac  # noqa: E402
from benchmarks.n64.tinybrain import test_q8_band, test_q8_reduce  # noqa: E402


def reducer():
    return ("\n".join(test_q8_reduce.ReducerLog.capture()) + "\n").encode()


def padded_reducer():
    original = test_q8_reduce.ReducerLog.capture()
    rows = original[:11] + ["Q8,PREP_STAMP,start=4294967285,quantized=0,end=2"]
    for n in range(24):
        i = n % 8
        check, count = original[11 + 2*i:13 + 2*i]
        rows.extend(r.replace(f"pass={i},", f"pass={n},") for r in (check, count))
        arm = count.split(",")[2]
        start = (2**32-11+100*n) % 2**32
        rows.append(f"Q8,REDUCE_STAMP,{arm},pass={n},start={start},last={(start+11)%2**32},"
                    f"end={(start+12)%2**32},vi_in=440,vi_out=33")
    return ("\n".join(rows + original[27:]) + "\n").encode()


def break_reducer():
    original = padded_reducer().decode().splitlines()
    rows = original[:12]
    restore = "Q8,BREAK_RESTORE,intr_break=1,sp_status=0x43"
    for n, flag in enumerate((1, 0, 0, 1, 1, 0, 0, 1) * 3):
        arm = "live_pos_fp16" if n % 8 in (0, 1, 6, 7) else "live_fp32"
        for row in original[12+3*n:15+3*n]:
            prefix, rest = row.split(",arm=")
            rows.append(f"{prefix},arm={arm}," + rest.split(",", 1)[1])
        rows.append(f"Q8,BREAK_STATE,arm={arm},pass={n},intr_break={flag},cpu_irq=1,"
                    f"sp_irq_mask=1,sp_status={3+64*flag:#04x}")
    rows.extend([restore, *original[84:-2]])
    for flag in range(2):
        rows.extend([original[-2], f"Q8,BREAK_SUMS,intr_break={flag},calls=48,sums=3072,errors=0"])
    return ("\n".join(rows + [restore, original[-1]]) + "\n").encode()


def selector():
    rows = []
    for name, first, second, bits, gate in runner.logs.CHECKS:
        rows.append(f"Q8_SELECT,CHECK,fixture={name},first={first},second={second},"
                    f"gap_bits={bits},rescore={gate},errors=0")
        if name in ("scrambled", "ascending"):
            for index, arm in enumerate(("one", "two", "two", "one", "two", "one", "one", "two")):
                count = 120 if arm == "two" else 100
                rows.append(f"Q8_SELECT,COUNT,fixture={name},arm=top_{arm},pass={index},total={count}")
    return ("\n".join(rows + [runner.logs.TERMINALS["select"]]) + "\n").encode()


IDLE = b"STATUS,heldout_x5_v6,passed\nSAVE_DMA_COMPLETE,DONE\n"


def pi_fixture(fallback=False):
    pi = runner.logs.q8_pi_log
    rows = [pi.BEGIN]
    for arm in ("immediate", "padded"):
        rows.append(f"Q8PI,COUNT_CHECK,arm={arm},pairs=256,mismatches=0,first_bad=0,kept_bad=0")
    if fallback:
        rows.append("Q8PI,UNSUPPORTED,reason=sc64_recorder_signature")
    for i, name in enumerate(pi.CASES):
        base = (1 << 32) - 80
        if fallback:
            name = f"fallback{i}"
        else:
            for j, tag in enumerate(pi.TAGS):
                lo = (base + 30*j) & 0xffffffff
                rows.append(f"MARK,{name},tag={tag:#x},lo={lo},hi={lo+8}")
        for j, (plane, length, _) in enumerate(pi.PLANES):
            start = (base + j*60 + 10) & 0xffffffff
            end = (start+19) & 0xffffffff
            rows.append(f"PI,{name},dataset={plane},bytes={length},start={start},end={end},count=19,bad=0")
        if not fallback and i in (1, 2):
            rows += [f"TRC,{name},events=10,lost=0,full=0,control=0x15",
                     "TE 4:10:24833 1:10:192 2:12:12 3:32:24576 4:10:24834",
                     "TE 4:64:24835 1:10:240 2:12:12 3:32:1536 4:10:24836"]
    rows.append(pi.FALLBACK if fallback else pi.END)
    return ("\n".join(rows) + "\n").encode()


def phase_fixture(fallback=False, mixed=False, anchor=False, dither=False, holdout=False):
    anchor = anchor or dither or holdout
    mixed = mixed or anchor
    pi = runner.logs.q8_pi_log
    base = pi_fixture(fallback).decode().splitlines()
    rows = base[:3] + ["Q8PI,VI_CONFIG,v_video=0x00900190,v_sync=525,start=144,end=400,"
                       "active_target=176,blank_target=32"]
    if mixed:
        rows[-1] = ("Q8PI,VI_CONFIG,v_video=0x00920192,v_sync=525,start=146,end=402,"
                    "active_target=370,blank_target=112")
    if anchor:
        rows[-1] = rows[-1].replace("370", "386").replace("112", "130")
    if holdout:
        rows[-1] = rows[-1].replace("386", "390").replace("130", "134")
    if dither:
        rows.append("Q8PI,DITHER_CONFIG,low_target=128,high_target=132,edge=146")
    if fallback:
        rows.append(base[3])
    for case in (pi.DITHER_CASES if dither else pi.MIXED_CASES if mixed else pi.PHASE_CASES):
        stage = ("MIXED" if mixed else "PHASE") + ("_PROBE" if fallback else "")
        on = case[-1] in "12"
        target = 176 if case.startswith("active") else 32
        if mixed:
            target = 370 if case.startswith("a2b") else 112
        if anchor:
            target = 386 if case.startswith("a2b") else 130
        if holdout:
            target += 4
        if dither:
            target = 128 if case.startswith("low") else 132
        mid = f"vi_mid={target+64}," if mixed else ""
        phase = "b2a" if dither else case[:-1]
        rows.append(f"Q8PI,{stage},{case},phase={phase},on={int(on)},target={target},"
                    f"vi_in={target+1},{mid}vi_out={target+70},ok=1")
        if anchor:
            first = 2**32-70
            edge = 146 if dither else target + (12 if holdout else 16)
            for kind, offset, line in (("ref_target", 782000, target),
                                       ("ref_edge", 782000-1490*(edge-target), edge), ("request", 400, target)):
                rows.append(f"Q8PI,VI_EDGE,{case},kind={kind},target={line},prev={line-1},raw={line+1},"
                            f"lo={first-offset},hi={first-offset+35},ok=1")
            if not fallback:
                rows.append(f"Q8PI,PI_LAUNCH,{case},vi_raw={target+1},vi_lo={first-20},vi_hi={first-5},"
                            f"len_lo={first+2},len_hi={first+6},ok=1")
        if not fallback:
            for label in ("weights", "scales"):
                rows.append(f"Q8PI,DATA_TIMING,{case},dataset={label},latency=40,pulse=0,page=15,release=0")
            i = 9 if on else 3
            rows.extend(r.replace(pi.CASES[int(on)], case) for r in base[i:i+(9 if on else 6)])
    rows += base[4:] if fallback else [pi.PHASE_END]
    return ("\n".join(rows) + "\n").encode()


def pipe_fixture(tuned=False):
    rows = test_q8_band.TimingLog.capture()[:10] + [
        "Q8PIPE,PREP,start=120,end=150,total=30",
        "Q8PIPE,BOARD,cart_a=0x10080000,cart_b=0x100a0000,bytes=104448,scale_offset=98304,"
        "slot_a=0x2f800,slot_b=0x4a000,lat=64,pwd=18,pgs=7,rls=3"]

    if tuned:
        rows.insert(10, "Q8PIPE,IMAGE,mode=image_c,boot=0x03071240,tuned=0x000f0028,"
                    "fast_raw=0x5b000000,trace_raw=0x08000000,ok=1")

    def stamp(value):
        return (value - 52) % 2**32

    for p, mode in enumerate(("serial", "overlap", "overlap", "serial")):
        launches, joins, computes = [0], [6], []
        for i in range(8):
            t = joins[i] + (30 if mode == "overlap" and i > 0 else 100) + 4
            computes.append(t + (8 if mode == "overlap" and i < 7 else 0))
            if i < 7:
                launches.append(t if mode == "overlap" else t + 72)
                joins.append(t + (79 if mode == "overlap" else 78))
        total = computes[-1] + 73
        key = f"pass={p},mode={mode}"
        if tuned:
            rows.append(f"Q8PIPE,PROFILE,pass={p},mode=image_c,boot=0x03071240,data=0x000f0028,"
                        "restored=0x03071240,fast_on=0x5b060080,fast_end=0x5b060012,fast_off=0x5b000001,ok=1")
        rows.append(f"Q8PIPE,CASE,{key},start={stamp(0)},end={stamp(total)},total={total},"
                    "vi_in=520,vi_out=9,pi_status=0x0,sp_status=0x3,ok=1")
        for i, (a, j, c) in enumerate(zip(launches, joins, computes)):
            wait = 30 if mode == "overlap" and i > 0 else 100
            rows.append(f"Q8PIPE,BAND,pass={p},band={i},slot={i % 2},launch_lo={stamp(a)},"
                        f"len_lo={stamp(a+4)},launch_hi={stamp(a+5)},"
                        f"compute_lo={stamp(c)},compute_hi={stamp(c+70)},"
                        f"join_lo={stamp(j)},join_hi={stamp(j+wait)},wait={wait},join_status=0x1,"
                        f"sp_in=11,run_wait=15,sp_out=3,reduce=32,winner={15 if i % 2 == 0 else 31}")
        rows.append(f"Q8PIPE,CHECK,{key},bytes=0,logit_bits=0")
    return ("\n".join(rows + ["Q8PIPE,END,pass=1,errors=0", "Q8,END,pass=1,errors=0", ""])).encode()


def scope_fixture():
    rows = pipe_fixture(tuned=True).decode().splitlines()[10:13]
    rows[-1] = rows[-1].replace("0x100a0000", "0x10099800")
    arms = "f0/c0/c1/f1/f1/c1/c0/f0"
    rows += [f"Q8SCOPE,PLAN,order={arms},bands=3/8,next=4/9,tiles=1/2/3/7/22/34",
             "Q8SCOPE,SETUP,kernel_lo=1,kernel_hi=2,act_lo=3,act_hi=4,preload=1536"]
    for p, arm in enumerate(arms.split("/")):
        active = int(arm[1])
        slow = int(arm[0] == "c")
        for band in (3, 8):
            for run in (("ref","scope") if p < 4 else ("scope","ref")):
                key = f"pass={p},band={band},run={run}"
                # The first sampled interval crosses the 32-bit Count wrap.
                lo = 2**32 - 20
                hi = 300 + 20*slow + active*slow + 8*(run == "scope")
                join = hi + 1 if active else lo - 2
                rows += [f"Q8SCOPE,PROFILE,{key},mode=image_c,boot=0x03071240,data=0x000f0028,"
                         "restored=0x03071240,fast_on=0x5b060080,fast_end=0x5b060012,fast_off=0x5b000001,ok=1",
                         f"Q8SCOPE,BAND,{key},arm={arm},lo={lo},hi={hi},stack=0x807ffff0,"
                         f"winner={31 if band == 3 else 15},launches=48,reads=48,early=47",
                         f"Q8SCOPE,PI,{key},launch_lo={lo-9},len_lo={lo-8},launch_hi={lo-7},"
                         f"join_lo={join},join_hi={join+1},status=0x0"]
                if run == "scope":
                    for i, tile in enumerate((1, 2, 3, 7, 22, 34)):
                        edges = ("lo", "in_hi", "launch_hi", "reduce_hi", "wait_hi", "out_hi", "hi")
                        times = [(lo+15+i*42+j*3+slow*(j>=3)) % 2**32 for j in range(7)]
                        stamps = ",".join(f"{k}={v}" for k,v in zip(edges,times))
                        busy = active and i < 2
                        rows.append(f"Q8SCOPE,TILE,pass={p},band={band},tile={tile},"
                                    f"pi_in=0x{int(busy)},pi_out=0x{int(busy)},{stamps}")
                rows.append(f"Q8SCOPE,CHECK,{key},bytes=0,logit_bits=0,ok=1")
    return ("\n".join(rows + ["Q8SCOPE,END,pass=1,runs=32,errors=0", "Q8,END,pass=1,errors=0", ""])).encode()


def dense_fixture(checkpoint=False, period=False, pipeline=False, lean=False, full=False, mixed=False,
                  resident=False, banks=False, projection=False, scatter=False, packet=False, retry=False,
                  path=False, fixed=False):
    lean = lean or full or resident
    pipeline = pipeline or lean
    period = period or pipeline
    n = 250 if full else 64 if period else 8
    checkpoint = checkpoint or period
    rows = pipe_fixture(tuned=True).decode().splitlines()[:13]
    if packet or retry or path or fixed:
        rows = rows[10:]
    rows[-1] = rows[-1].replace("0x100a0000", "0x10099800")
    rows.append(f"Q8PIPE,LAYOUT,base=0x10080000,stride=104448,bands={n},page=131072")
    modes = (("larger_first", "checkpoint", "checkpoint", "larger_first") if checkpoint else
             ("file_order", "larger_first", "larger_first", "file_order"))
    if pipeline:
        modes = ("serial", "tile", "retimed", "retimed", "tile", "serial")
        if full:
            modes = ("serial", "retimed", "retimed", "serial")
        if mixed:
            modes = ("retimed",) * (8 if banks else 4)
        if resident:
            modes = ("retimed", "resident", "adjusted", "adjusted", "resident", "retimed")
            if full:
                modes = ("adjusted",)*4 if projection else ("retimed", "adjusted", "adjusted", "retimed")
                if scatter:
                    modes = ("adjusted",)*8
                if packet:
                    modes = ("a", "b", "c", "c", "b", "a")
                if retry:
                    modes = ("c", "d", "e", "e", "d", "c")
                if path:
                    modes = ("f", "c", "e", "e", "c", "f")
                if fixed:
                    modes = ("c", "d", "p", "p", "d", "c")
        rows.append("Q8PIPE,TILE_PLAN,order=" + "/".join(modes) + ","
                    "tiles=48,inputs=512/2048,output=256,dmem=0/512/2560,scratch=1")
        if lean:
            rows.append("Q8PIPE,TIMING,scope=band,stages=absent")
        if resident:
            rows.append("Q8PIPE,RESIDENT_PLAN,preload=1536,inputs=2048,output=256,dmem=0/1536/3584,pc=0/8/16")
        if packet:
            rows.append("Q8PIPE,PACKET_PLAN,order=a/b/c/c/b/a,"
                        "a=slices_adjusted,b=biased_adjusted,c=biased_retimed")
        if retry:
            rows.append("Q8PIPE,RETRY_PLAN,order=c/d/e/e/d/c,"
                        "c=control,d=alternate_single,e=primary_retry")
        if path:
            rows.append("Q8PIPE,PATH_PLAN,order=f/c/e/e/c/f,"
                        "f=fast_control,c=retry_control,e=fast_primary_retry")
        if fixed:
            rows.append("Q8PIPE,FIXED_PLAN,order=c/d/p/p/d/c,"
                        "c=control,d=alternate_single,p=primary")
    for p, mode in enumerate(modes):
        total = n*1000
        key = f"pass={p},mode={mode}"
        rows += [f"Q8PIPE,PROFILE,pass={p},mode=image_c,boot=0x03071240,data=0x000f0028,"
                 "restored=0x03071240,fast_on=0x5b060080,fast_end=0x5b060012,fast_off=0x5b000001,ok=1",
                 f"Q8PIPE,CASE,{key},start=0,end={total},total={total},vi_in=180,vi_out=191,"
                 "pi_status=0x0,sp_status=0x3,ok=1"]
        if resident:
            # Counter wraps after ACT and just before the first PI transfer.
            preload = 0 if mode == "retimed" else 1536
            delta = 10 if preload else 4
            rows += [f"Q8PIPE,KERNEL,{key},lo=4294967256,hi=4294967266,total=10",
                     f"Q8PIPE,ACT,{key},lo=4294967276,hi={4294967276+delta},total={delta},"
                     f"writeback=1536,preload={preload}"]
        if full:
            rows.append(f"Q8PIPE,GLOBAL,pass={p},lo={total+10},hi={total+40},total=30,"
                        "winner=15,value_bits=0x42c975fc")
        hits = set()
        sizes = [2048*min(51, 64 - (i*51) % 64) for i in range(n)]
        if mode == "checkpoint" or pipeline:
            expected = (21, 21, 22, 23, 23, 24, 25, 26, 26, 27, 28, 29, 29,
                        30, 31, 32, 32, 33, 34, 34, 35, 36, 37, 37, 38)
            for band, size in enumerate(sizes):
                if size == 104448:
                    continue
                tile = expected[max(size, 104448-size)//2048 - 26]
                if mode in ("retimed", "resident"):
                    tile = runner.logs.q8_pipe_log.RETIMED[band % 64]
                elif mode in ("adjusted", "a", "b"):
                    tile = runner.logs.q8_pipe_log.ADJUSTED[band % 64]
                elif mode in ("c", "f"):
                    tile = runner.logs.q8_pipe_log.PACKET_TILES[band % 64]
                elif mode == "d":
                    tile = runner.logs.q8_pipe_log.PACKET_SINGLE[band % 64]
                elif mode in ("e", "p"):
                    tile = runner.logs.q8_pipe_log.PACKET_EARLY[band % 64]
                lo = 1000*band-400
                if mode == "e" and band % 3 and runner.logs.q8_pipe_log.PACKET_RETRY[band % 64]:
                    rows.append(f"Q8PIPE,PROBE,pass={p},band={band},tile={tile},lo={lo-90},hi={lo-80},"
                                "status=1,result=busy")
                    tile = runner.logs.q8_pipe_log.PACKET_RETRY[band % 64]
                    tag = "RETRY"
                else:
                    tag = "PROBE"
                if band % 2:
                    hits.add(band)
                if mode == "e" and tag == "PROBE" and runner.logs.q8_pipe_log.PACKET_RETRY[band % 64]:
                    hits.add(band)
                outcome = "status=0,result=hit" if band in hits else "status=1,result=busy"
                rows.append(f"Q8PIPE,{tag},pass={p},band={band},tile={tile},lo={lo},hi={lo+55},{outcome}")
        for i, size in enumerate(sizes):
            t = i*1000
            order = [0] if size == 104448 else (
                [1, 0] if mode != "file_order" and size < 52224 else [0, 1])
            stages = "" if lean else "sp_in=20,run_wait=30,sp_out=10,reduce=100,"
            rows.append(f"Q8PIPE,BAND,pass={p},band={i},slot={i%2},chunks={len(order)},"
                        f"first_part={order[0]},compute_lo={t+500},compute_hi={t+800},"
                        f"{stages}winner={15 if i%2==0 else 31}")
            if pipeline:
                probe = 55 if i+1 < n and sizes[i+1] < 104448 else 0
                early = 0 if mode == "serial" else 47
                stamps = "" if lean else f"setup={120-probe},probe={probe},winner_count=20,"
                rows.append(f"Q8PIPE,TILE,pass={p},band={i},{stamps}launches=48,reads=48,"
                            f"early={early},fill=1,drain=1")
            for j, part in enumerate(order):
                a = (t-600 if i else 0) if j == 0 else t+200
                b = t + 20 + j*200
                if i in hits:
                    if j == 0:
                        b = t-395
                    else:
                        a = t-365
                offset, amount = (size, 104448-size) if part else (0, size)
                rows.append(f"Q8PIPE,CHUNK,pass={p},band={i},part={part},order={j},"
                            f"offset={offset},bytes={amount},launch_lo={a},len_lo={a+7},"
                            f"launch_hi={a+10},join_lo={b},join_hi={b+25},wait=25,join_status=0")
        rows.append(f"Q8PIPE,CHECK,{key},bytes=0,logit_bits=0")
        if full:
            rows.append(f"Q8PIPE,GLOBAL_CHECK,pass={p},ties=125,ok=1")
    return ("\n".join(rows + ["Q8PIPE,END,pass=1,errors=0", "Q8,END,pass=1,errors=0", ""])).encode()


def projection_fixture(scatter=False):
    transport = runner.logs.q8_projection_log
    raw = dense_fixture(full=True, resident=True, projection=True,scatter=scatter).decode()
    # Activation precedes untimed prime. Early list and sweep straddle Count wrap.
    raw = raw.replace("lo=4294967256,hi=4294967266", "lo=4294966756,hi=4294966766")
    raw = raw.replace("lo=4294967276,hi=4294967286", "lo=4294966776,hi=4294966786")
    rows = []

    def listing(phase, first, stamp, obs):
        tail = obs[-1][1]
        name = f"pass={n},phase={phase}"
        second = (stamp+3, stamp+5) if phase == "cross" else (0, 0)
        rows.append(f"PROJ,LIST,{name},first={first},tail={tail},stage0_lo={stamp},stage0_hi={stamp+2},"
                    f"stage1_lo={second[0]},stage1_hi={second[1]},post_lo={stamp+6},post_hi={stamp+9}")
        for i, (lo, head, busy) in enumerate(obs):
            status = 0x80000000 | (head % 64) << 16 | busy << 15 | tail % 64
            rows.append(f"PROJ,POLL,{name},index={i*7},lo={lo},hi={lo+1},raw={status:#x},head={head}")
        for i, key, slot, lba, cart in transport.descriptors(phase, 100001, policy):
            if isinstance(lba,tuple):
                lba = lba[0]
            rows.append(f"PROJ,DESC,{name},index={i},id={key},slot={slot},lba={lba},cart={cart:#x}")

    n = 0
    for line in raw.splitlines():
        if line.startswith("Q8PIPE,LAYOUT,"):
            rows.extend([transport.DISTINCT,transport.EXTENTS] if scatter else [transport.PLAN])
            rows.append("PROJ,EXTENT,file_lba=100001,end_sector=18160,"
                        "replace=0x02f20000,landing=0x03700000,limit=0x03800000")
        if line.startswith("Q8PIPE,CASE,"):
            cross = scatter or n in (1, 2)
            policy = transport.SCATTER[n][0] if scatter else None
            listing("prime", 0, 4294966980, [(4294967100, 19, 0)])
            start = 4294967200 if cross else 4294967292
            if cross:
                rows.append(f"PROJ,CHOICE,pass={n},phase=cross,lo={start},hi={start+15},count=57")
                if scatter:
                    rows.append(f"PROJ,ORDER,pass={n},policy={policy},lo={start+16},hi={start+18}")
                listing("cross", 19, start+(52 if scatter else 20), [(250045, 81, 1), (250055, 82, 1), (250060, 82, 0)])
            extra = 30 if scatter else 0
            rows.append(f"PROJ,CHOICE,pass={n},phase=post,lo={250075+extra},hi={250078+extra},count=8")
            k = 82 if cross else 19
            listing("post", k, 250080+extra, [(250100+extra, k, 1), (250220, k+8, 0)])
            name = transport.SCATTER[n] if scatter else ("b" if cross else "a")+str(n)
            if scatter:
                enabled = transport.RECORD[n]
                # Hardware emits the arm marker before OPEN. It counts
                # toward the snapshot without moving either timing anchor.
                events = [(-75,4,0),(-60,4,0x6201)]
                for j in range(63):
                    events.extend((j*3900+t,5,v) for t,v in ((45,2),(90,3),(3735,2),(3750,0)))
                events.append((250080,4,0x6202))
                count = len(events)*enabled
                rows.extend([f"PROJ,WATCH,pass={n},on={enabled},arm_lo={start+19},arm_hi={start+21},"
                             f"snap_lo=250091,snap_hi=250094,reg={0x8800+2*count if enabled else 0x800},"
                             f"stable=1,clear=1,events={count},jobs={enabled*63},ok=1",
                             f"MARK,{name},tag=0x6201,lo={start+26},hi={start+46}",
                             f"MARK,{name},tag=0x6202,lo=250070,hi=250090"])
                if enabled:
                    rows.append(f"TRC,{name},events={count},lost=0,full=0,control=0x0b")
                    prev, words = 0, []
                    for when, kind, value in events:
                        tick = (when+90)//15
                        words.append(f"{kind}:{tick-prev}:{value}")
                        prev = tick
                    rows.append("TE "+" ".join(words))
            rows.extend([f"PROJ,CHECK,pass={n},pages=71,lower=0x02f1fe00,choices=1,bytes=1",
                         f"PROJ,CASE,pass={n},case={name},confirm_lo={250065+extra},"
                         f"confirm_hi={250070+extra},start={start},end=250221,total={250221+2**32-start},ok=1"])
            n += 1
        if line.startswith("Q8PIPE,END,"):
            rows.append(f"PROJ,END,mode=image_c,cases={8 if scatter else 4},errors=0")
        rows.append(line)
    return ("\n".join(rows)+"\n").encode()


def head_sd_fixture(banks=False):
    # Dense timestamps start at zero. The outer interval crosses Count wrap
    # in each case, with no SD status read crossed by any dense operation.
    mix = runner.logs.q8_mixed_log
    head = deque(dense_fixture(lean=True, mixed=True, banks=banks).decode().splitlines())
    rows = [head.popleft() for _ in range(13)] + [mix.BANK_PLAN if banks else mix.PLAN]
    for i, (sec, cart) in enumerate(zip(mix.OFFSETS, mix.BANK_CART if banks else mix.CART)):
        rows.append(f"MIX,WINDOW,index={i},file_sector={sec},lba={100000+sec},cart={cart},sectors=2448")
    rows.extend(head.popleft() for _ in range(3))
    arms = mix.BANK_ARMS if banks else mix.ARMS
    for n, name in enumerate(arms):
        serial = name.startswith("serial")
        jobs = 33
        if banks:
            bank, parts = (0 if n in (0, 3, 4, 7) else 2), (3 if n in (0, 1, 6, 7) else 4)
            jobs = (39, 51)[parts-3]
            rows.append(f"MIX,BANK,case={name},bank={bank},parts={parts},jobs={jobs},"
                        f"cart=0x0{bank}800000")
        for tag in ("PREFILL", "CHECK"):
            for i, sec in enumerate(mix.OFFSETS):
                source = f"source_lba={100001+sec}," if tag == "PREFILL" else ""
                rows.append(f"MIX,{tag},case={name},index={i},{source}bytes=1253376,bad=0,guard=0,ok=1")
        initial = 55000 if serial else 240
        end = initial+64450

        def stamp(t):
            return (t-initial) & mix.MASK

        visits = [(0, 200, 0), (20, 51000, jobs)] if serial else [(0, 64400, jobs)]
        last = visits[-1][1]
        rows.append(f"MIX,CASE,pass={n},case={name},start={stamp(0)},post_lo={stamp(0)},"
                    f"post_hi={stamp(90)},guest_done={stamp(last)},head_lo={stamp(last-20)},"
                    f"head_hi={stamp(last)},end={stamp(end)},total={end},fast=0x5b060012,ok=1")
        events = [(-75, 4, 0x6201)]
        for i in range(jobs):
            period = 1200 if banks else 1500
            events.extend((i*period+offset, 5, v) for offset, v in
                          ((270, 2), (300, 3), (period-100, 2), (period-70, 0)))
        events.append((end+75, 4, 0x6202))
        rows += [f"MIX,TRACE,case={name},vi_in=52,vi_out=106,stable=1,clear=1,"
                 f"reg={0x8800+len(events)*2},fast_sampled=1,fast_ok=1,dumped=1",
                 f"MIX,POLLS,case={name},total={visits[-1][0]+1},retained={len(visits)},head={jobs}"]
        for idx, hi, seen in visits:
            rows.append(f"MIX,POLL,case={name},index={idx},lo={stamp(hi-20)},hi={stamp(hi)},"
                        f"status=0x{0x80000000+jobs+(seen<<16):08x},head={seen}")
        rows += [f"MARK,{name},tag=0x6201,lo={stamp(-90)},hi={stamp(-60)}",
                 f"MARK,{name},tag=0x6202,lo={stamp(end+60)},hi={stamp(end+90)}",
                 f"TRC,{name},events={len(events)},lost=0,full=0,control=0x0b"]
        prior, triples = 0, []
        for t, kind, value in events:
            ticks = round((t+120)/15)
            triples.append(f"{kind}:{ticks-prior}:{value}")
            prior = ticks
        rows.append("TE " + " ".join(triples))
        while head:
            rows.append(head.popleft())
            if rows[-1].startswith("Q8PIPE,CHECK,"):
                break
    rows.append(f"MIX,END,mode=image_c,cases={len(arms)},errors=0")
    return ("\n".join(rows + list(head) + [""])).encode()


def stream_fixture(pace=False):
    sd, stream = runner.logs.q8_sd_log, runner.logs.q8_sd_stream
    rows = [sd.BOOT, stream.PACE_PLAN if pace else stream.PLAN,
            "SDOV,FILE,lba=4096,sectors=2448,contiguous=1,block=1",
            "SDOV,STREAM_WARM,prefill_job=8,bytes=65536,distinct=1"]
    for n in range(32):
        plan = stream._treatment(n, pace)
        name = plan["case"]
        paced, on, poll = plan["paced"], plan["on"], plan["poll_us"]
        stride = 2800 if paced else 375
        if pace:
            stride = 420 + plan["delay_us"]*375//8
        origin = 2**32 - 150

        def stamp(t):
            return (origin+t) % 2**32

        events_count = 34 + (7 if plan.get("delay_us") == 80 else 0)
        reg = 0x8800+events_count*2 if on else 0
        rows.append(f"SDOV,STREAM,case={name},pass={plan['pass']},paced={paced},"
                    f"adjacent={plan['adjacent']},poll_us={poll},on={on},vi_in=178,vi_out=212,"
                    f"setup_lo={origin-400},setup_hi={origin-300},start={origin},polls=16,"
                    f"reg=0x{reg:04x},stable={on},clear=1")
        if pace:
            rows[-1] += f",delay_us={plan['delay_us']}"
        for i in range(8 if paced else 1):
            rows.append(f"SDOV,SUBMIT,case={name},tail={i+1 if paced else 8},"
                        f"lo={stamp(i*stride)},hi={stamp(i*stride+20)}")
        end = 7*stride+300
        rows += [f"MARK,{name},tag=0x6201,lo={stamp(-80)},hi={stamp(-70)}",
                 f"MARK,{name},tag=0x6202,lo={stamp(end+70)},hi={stamp(end+80)}"]
        events = [(-75, 4, 0x6201)]
        for i in range(8):
            at = i*stride
            for j, dt in enumerate((40, 300)):
                head = i + j
                tail = i + 1 if paced else 8
                raw = (0x80000000 if head == tail else 0x88008000) | head << 16 | tail
                rows.append(f"SDOV,POLL,case={name},index={2*i+j},lo={stamp(at+dt-5)},"
                            f"hi={stamp(at+dt)},status=0x{raw:08x}")
            events.extend([(at+50, 5, 2), (at+65, 5, 3), (at+215, 5, 2), (at+230, 5, 0)])
        if on:
            rows.append(f"TRC,{name},events={events_count},lost=0,full=0,control=0x09")
            events.append((end+75, 4, 0x6202))
            prior = 0
            triples = []
            for t, kind, value in events:
                ticks = round((t+80)*64/30)
                while ticks-prior > 8191:
                    triples.append("0:8191:0")
                    prior += 8191
                triples.append(f"{kind}:{ticks-prior}:{value}")
                prior = ticks
            rows.append("TE " + " ".join(triples))
    return ("\n".join(rows + [stream.END, ""])).encode()


def restart_fixture(phase=False, crossed=False, split=False, holdout=False):
    sd, restart = runner.logs.q8_sd_log, runner.logs.q8_sd_restart
    phase = phase or crossed or split or holdout
    rows = [sd.BOOT, restart.SPLIT_PLAN if split else restart.CROSS_PLAN if crossed else restart.PHASE_PLAN if phase else restart.PLAN]
    if holdout:
        rows[1] = restart.HOLDOUT_PLAN
    origin = 2**32-128

    def stamp(t):
        return (origin+t) & restart.MASK

    offsets = (4896, 7344, 9792, 12240, 14688, 17136) if holdout else (4896, 7344)
    for source, offset in zip("abcdef", offsets):
        lba = 12345+offset
        nominal = 0x02020000 if crossed else 0x02000000
        rows.append(f"SDOV,FILE,bundle={source},lba={lba},sectors=2448,offset={offset},"
                    f"cart=0x{nominal:08x},contiguous=1,block=1")
        order = restart.CROSS_PAIRS+restart.CROSS_PAIRS[::-1] if crossed else [
            (v, None) for v in (restart.PHASE_ORDER if phase else restart.ORDER)]
        if split:
            order = [(k, None) for k in (144, 160) for _ in range(8)]
        if holdout:
            order = [(k, None) for k in (144, 160, 160, 144)]
        for n, (unit, d) in enumerate(order):
            name, jobs = f"{source}{unit}_{n}", 10 if phase else 2048//unit+3
            tag = "PHASE" if phase else "RESTART"
            shape = f"arm={n},k={unit},tail={400-unit}" if phase else f"unit={unit}"
            poison = layout = reads = ""
            if split:
                cut = (0, 96, 112, 128, 128, 112, 96, 0)[n % 8]
                shape = f"arm={n},k={unit},cut={cut},tail={400-unit}"
                jobs = 18 if cut else 10
                name, tag = f"{source}{unit}_{cut}_{n}", "PHASE_SPLIT"
            if crossed:
                tag, name = "PHASE_CROSS", f"{source}{unit}_{d}_{n}"
                shift = d-unit
                base = nominal+shift*512
                shape = f"arm={n},k={unit},d={d},tail={400-unit}"
                count_pi = {0: 20, -60: 30, 60: 29}[shift]
                poison = f"cart=0x{base:08x},pi_reads={count_pi},"
                layout = (f"stage_base=0x{base:08x},stage_end=0x{base+2448*512:08x},"
                          f"center_lba={lba+unit},center_cart=0x{nominal+d*512:08x},")
                reads = "readback_pi=20,"
            end, count = jobs*3000, 4*jobs+2
            rows += [f"SDOV,PREFILL,case={name},source_lba={lba+1},sectors=2448,chunk=128,tail=16,reads=20,{poison}bad=0,ok=1",
                     f"SDOV,{tag},case={name},source={source},{shape},jobs={jobs},{layout}"
                     f"setup_lo={stamp(-800)},setup_hi={stamp(-700)},stage_lo={stamp(-600)},stage_hi={stamp(-200)},"
                     f"post_lo={origin},post_hi={stamp(30)},end={stamp(end)},polls={jobs+1},vi_in=178,vi_out=52,"
                     f"reg=0x{0x8800+2*count:04x},stable=1,clear=1,complete=1,trace_ok=1,readback=1,"
                     f"{reads}bytes_bad=0,guard_bad=0,ok=1",
                     f"MARK,{name},tag=0x6201,lo={stamp(-80)},hi={stamp(-70)}",
                     f"MARK,{name},tag=0x6202,lo={stamp(end+70)},hi={stamp(end+80)}"]
            events = [(-75, 4, 0x6201)]
            for i in range(jobs+1):
                hi = i*3000 if i else 90
                raw = (0x80000000 if i == jobs else 0x88008000) | i << 16 | jobs
                rows.append(f"SDOV,POLL,case={name},index={i},lo={stamp(hi-10)},hi={stamp(hi)},status=0x{raw:08x}")
                if i < jobs:
                    events += [(i*3000+d, 5, v) for d, v in ((300, 2), (315, 3), (2550, 2), (2560, 0))]
            events.append((end+75, 4, 0x6202))
            previous, triples = 0, []
            for t, kind, value in events:
                ticks = round((t+80)*64/30)
                triples.append(f"{kind}:{ticks-previous}:{value}")
                previous = ticks
            rows += [f"TRC,{name},events={count},lost=0,full=0,control=0x09", "TE " + " ".join(triples)]
    terminal = restart.CROSS_END if crossed else restart.PHASE_END if phase else sd.CADENCE_END
    if holdout:
        terminal = restart.HOLDOUT_END
    return ("\n".join(rows + [terminal, ""])).encode()


def engine_fixture():
    sd, engine = runner.logs.q8_sd_log, runner.logs.q8_sd_engine
    lines = [sd.BOOT, engine.PLAN, "SDOV,FILE,lba=4096,sectors=2448,contiguous=1,block=1",
             engine.WARM]
    origin = 2**32 - 96
    for arm in engine.ARMS:
        for index in range(4):
            name = f"{arm}_{index}"
            stock, on = int(arm == "stock16"), int(index in (1, 2))
            sectors = 1 if arm == "list1" else 16
            lines += [
                f"SDOV,ENGINE,case={name},stock={stock},sectors={sectors},on={on},vi_in=179,vi_out=181,"
                f"setup_lo={origin-500},setup_hi={origin-300},start={origin},posted={origin+25},"
                f"polls=2,reg=0x{0x8810 if on else 0:04x},stable={on},clear=1",
                f"MARK,{name},tag=0x6201,lo={origin-80},hi={origin-70}",
                f"MARK,{name},tag=0x6202,lo=524,hi=544",
                f"SDOV,POLL,case={name},index=0,lo=194,hi=214,status=0x{0x80000073 if stock else 0x80008001:08x}",
                f"SDOV,POLL,case={name},index=1,lo=484,hi=504,status=0x{0x73 if stock else 0x80010001:08x}",
            ]
            if on:
                lines += [f"TRC,{name},events=8,lost=0,full=0,control=0x09",
                          "TE 4:10:25089 5:200:1 5:100:3 5:150:7 5:50:3 5:300:1 5:50:0 4:654:25090"]
    return ("\n".join(lines + [sd.CADENCE_END]) + "\n").encode()


def sd_fixture(cadence=False, consumer=False, empty=1, volume=False, join=False, extent=False,
               window=False, rsp=False, look=False, late=False, watch=False, live=False, scan=False,
               resident=False, retire=False, cache=False):
    scan = scan or retire
    watch = watch or scan
    look = look or watch or live or resident or cache
    rsp = rsp or look
    window = window or rsp
    extent = extent or window
    consumer = consumer or volume or join
    sd = runner.logs.q8_sd_log
    rows = [sd.BOOT]
    if consumer:
        rows.append(sd.JOIN_PLAN if join else sd.VOLUME_PLAN if volume else sd.CONSUMER_PLAN)
    if cadence:
        rows.append(sd.CADENCE_PLAN)
    if extent:
        rows.append(sd.EXTENT_PLAN)
    if window:
        rows.append(sd.WINDOW)
    if rsp:
        rows.append(sd.RSP_PLAN)
    if cache:
        rows.extend([sd.LOOK_PLAN.replace("serial0/look1/look2/serial3", "alias0/clear1/clear2/alias3"),
                     sd.CACHE_PLAN])
    elif resident:
        rows.extend([sd.LIVE_LOOK_PLAN.replace("live", "resident"), sd.RESIDENT_PLAN])
    elif live:
        rows.extend([sd.LIVE_LOOK_PLAN, sd.LIVE_PLAN])
    elif look:
        rows.append(sd.LOOK_PLAN)
    if watch:
        rows.append(sd.WATCH_PLAN)
    if retire:
        rows.extend([sd.WINDOW_SCAN, sd.RETIRE_PLAN])
    elif scan:
        rows.append(sd.SCAN_PLAN)
    rows.append("SDOV,FILE,lba=65536,sectors=2448,contiguous=1,block=1")
    plans = [(0, 65536), (2097152, 65536)]
    if cadence:
        plans = [(2097152, b) for b in (16384, 32768, 65536)]
    if consumer:
        plans = [(2097152, b) for b in (16384, 32768)]
        offset = 0
        for band, size in enumerate(sd.SIZES):
            rows.append(f"SDOV,CONSUMER_CAL,band={band},offset={offset},bytes={size},"
                        f"lo=4294967295,hi=4,sum={band+13},ok=1")
            offset += size
    if volume:
        plans = [(bg, 32768) for bg in (0, 1048576, 1572864)]
    if join:
        plans = [(2097152, 32768)]
    if extent:
        plans = [(0, 65536)] * (1 if rsp else 5 if window else 3)
    for plan, (bg, stride) in enumerate(plans):
        jobs = 153
        if extent:
            kind, jobs = (("short", 153), ("natural", 28), ("uniform", 12),
                          ("hybrid", 11), ("compact", 10))[3 if rsp else plan]
            rows.append(f"SDOV,EXTENT,kind={kind},jobs={jobs}")
        if volume:
            rows.append(f"SDOV,VOLUME,bg={bg},burst={stride}")
        elif not join and (cadence or consumer):
            rows.append(f"SDOV,CADENCE,burst={stride}")
        names = (sd.PAIRED["cache"] if cache else sd.PAIRED["resident"] if resident else sd.LIVE_CASES if live else
                 sd.LOOK_CASES if look else sd.JOIN_CASES if join else
                 sd.CONSUMER_CASES if consumer else sd.CASES)
        for no, name in enumerate(names * (4 if retire else 2 if watch else 1)):
            dense = retire and no >= 8
            release = 2589400 if dense else 2597300
            key = f"case={name},bg={bg}"
            if extent:
                rows.append(f"SDOV,PREFILL,case={name},source_lba=65537,sectors=2448,"
                            "chunk=128,tail=16,reads=20,bad=0,ok=1")
            overlap = name.startswith("overlap")
            if cache:
                rows.append(f"SDOV,RSP_CACHE,case={name},id={name[:-1]},entry={sd.CACHE_ENTRIES[name[:-1]]:#x}")
            if live:
                rows.append(f"SDOV,RSP_REDUCER,case={name},id={name[:-1]}")
            if resident:
                preload = 1536 if name.startswith("resident") else 0
                rows.append(f"SDOV,RSP_RESIDENT,case={name},id={name[:-1]},setup_start=4294966004,"
                            f"load_done=4294966120,setup_end={4294966323 if preload else 4294966120},"
                            f"activation_bytes={preload}")
            if join:
                rows.append(f"SDOV,JOIN_ARM,{key},overlap={int(overlap)}")
            elif consumer:
                rows.append(f"SDOV,CONSUMER_ARM,{key},enabled={int(name.startswith('on'))}")
            t = 2**32 - 10
            rows.append(f"SDOV,CASE,{key},lba=65536,start={t}")
            sent = done = band = part = used = pos = 0
            sizes = [52224] * 16 + [34816] * 12
            limit = sizes[0]
            pubs = 0
            empties = 0
            while done < jobs or band < 28 or used < bg:
                n = min(jobs, done + 63) - sent
                if n:
                    rows.append(f"SDOV,PUB,{key},first={sent},jobs={n},lo={t%2**32},hi={(t+3)%2**32}")
                    pubs += 1
                    t += 4
                    if retire:
                        t += release-4
                    elif watch:
                        t += 20000
                    sent += n
                previous = band
                first_event = len(rows)
                covered = 8192*done if jobs == 153 else 104448*done if jobs == 12 else sum(sizes[:done])
                if jobs == 11:
                    covered = 512 * sum(([102] + [256]*8 + [230, 68])[:done])
                elif jobs == 10:
                    covered = 512 * (144 + 256*(done-1)) if done else 0
                if look and pos == limit and band < 28:
                    band += 1
                    part = 0
                    if band < 28:
                        limit += sizes[band]
                elif band < 28 and (done == jobs or (look or consumer or name.startswith("band"))
                                    and limit <= covered):
                    size = min(limit-pos, 131072-pos%131072)
                    rows.append(f"SDOV,PI,{key},kind=expert,index={band},part={part},"
                                f"offset={0x2000000+pos:#010x},bytes={size},start={t%2**32},end={(t+5)%2**32}")
                    t += 6
                    pos += size
                    part += 1
                    if pos == limit:
                        band += 1
                        part = 0
                        if band < 28:
                            limit += sizes[band]
                elif used < bg:
                    addr = 0x60000 + used % 65536
                    rows.append(f"SDOV,PI,{key},kind=background,index={used//stride},part=0,"
                                f"offset={addr:#010x},bytes={stride},start={t%2**32},end={(t+5)%2**32}")
                    t += 6
                    used += stride
                if consumer and len(rows) > first_event:
                    rows[-1] += f",lo={(t-7)%2**32},hi={t%2**32},status=8,ok=1"
                    t += 1
                if done < jobs and not (late and previous != band and previous == 0):
                    n = jobs-done if look else min(7 if jobs == 153 else 1, jobs-done)
                    if late and done == 0:
                        n = 1
                    if consumer and empties < empty:
                        n = 0
                        empties += 1
                    if n or empties <= 512:
                        rows.append(f"SDOV,HEAD,{key},first={done},jobs={n},lo={t%2**32},"
                                    f"hi={(t+2)%2**32},head={(done+n)%64}")
                        if consumer:
                            raw = 0x80000000 | ((done+n)%64 << 16) | sent%64
                            rows[-1] += f",sent={sent},status={raw:#x},ok=1"
                    t += 3
                    done += n
                if rsp and previous != band:
                    role = "gate" if previous < 8 else "up" if previous < 16 else "down"
                    async_pi = look and (live or resident or cache or name.startswith("look")) and band < 28 and done == jobs
                    if async_pi:
                        launch = t
                        t += 3
                    rows.append(f"SDOV,RSP,{key},band={previous},role={role},offset={pos-sizes[previous]},"
                                f"bytes={sizes[previous]},calls={24 if previous < 16 else 16},"
                                f"lo={t%2**32},hi={(t+17)%2**32},winner={previous+1},bad=0")
                    t += 17
                    if async_pi:
                        size = min(limit-pos, 131072-pos%131072)
                        addr = 0x2000000+pos
                        rows.append(f"SDOV,PI,{key},kind=expert,index={band},part=0,offset={addr:#x},"
                                    f"bytes={size},start={(launch+1)%2**32},end={(t+3)%2**32}")
                        rows.append(f"SDOV,RSP_LOOK,case={name},from={previous},to={band},offset={addr:#x},"
                                    f"bytes={size},launch_lo={launch%2**32},len={(launch+1)%2**32},"
                                    f"launch_hi={(launch+2)%2**32},join_lo={(t+1)%2**32},"
                                    f"join_hi={(t+3)%2**32},status=8,ok=1")
                        t += 3
                        pos += size
                        part = 1
                if consumer and (join or name.startswith("on")) and previous != band:
                    paired = join and used < bg
                    if paired:
                        wait = t + (12 if overlap else 3)
                        rows.append(f"SDOV,JOIN,{key},index={used//stride},band={previous},"
                                    f"offset={0x60000 + used % 65536:#010x},bytes={stride},"
                                    f"lo={t%2**32},start={(t+1)%2**32},launched={(t+2)%2**32},"
                                    f"wait={wait%2**32},end={(t+13)%2**32},hi={(t+14)%2**32},status=8,ok=1")
                        used += stride
                        t += 3 if overlap else 15
                    rows.append(f"SDOV,CONSUME,{key},band={previous},offset={pos-sizes[previous]},"
                                f"bytes={sizes[previous]},lo={t%2**32},scan={(t+2)%2**32},hi={(t+7)%2**32},"
                                f"sum={previous+13},expected={previous+13},ok=1")
                    t += 8
                    if paired and overlap:
                        t += 4
                    if paired and done < sent:
                        raw = 0x80000000 | (done % 64 << 16) | sent%64
                        rows.append(f"SDOV,HEAD,{key},first={done},jobs=0,lo={t%2**32},"
                                    f"hi={(t+2)%2**32},head={done%64},sent={sent},status={raw:#x},ok=1")
                        t += 3
                        empties += 1
            polls = (1+int(late) if look else 22 if jobs == 153 else jobs) + empties
            polls += int(scan) + int(dense)
            rows.append(f"SDOV,CASE_END,{key},end={t%2**32},issue={3*pubs},observe={2*polls},"
                        f"total={t%2**32+10},polls={polls},sd_bad=0,pi_bad=0,disarmed=1,overflow=0,errors=0")
            if rsp:
                rows[-1] += ",rsp_bad=0"
            if watch:
                on = (no & 1) ^ ((no >> 2) & 1)
                if retire:
                    rows.append(f"SDOV,RETIRE,case={name},dense={int(dense)},entered=1,"
                                f"begin=2449990,end={release-7},index=1,reads={1+int(dense)},"
                                "before=0,after=11,pi=0x0")
                events = [(-75, 4, 0x6201)]
                for j in range(11):
                    shift = 2589300-10900 if retire and j == 10 else 0
                    events.extend([(50+j*1000+shift, 5, 3), (900+j*1000+shift, 5, 0)])
                events.append((t % 2**32+85, 4, 0x6202))
                prev, triples = 0, []
                for ts, kind, value in events:
                    tick = round((ts+80)*64/30)
                    while tick-prev > 8191:
                        triples.append("0:8191:0")
                        prev += 8191
                    triples.append(f"{kind}:{tick-prev}:{value}")
                    prev = tick
                reg = 0x8800 + 2*len(triples) if on else 0
                rows += [f"SDOV,WATCH,case={name},on={on},vi_in=178,vi_out=190,"
                         f"start={2**32-10},reg={reg:#06x},stable={on},clear=1",
                         f"MARK,{name},tag=0x6201,lo={2**32-90},hi={2**32-80}",
                         f"MARK,{name},tag=0x6202,lo={t%2**32+70},hi={t%2**32+80}"]
                if scan:
                    rows.append(f"SDOV,POLL,case={name},index=0,lo=14990,hi=14992,status=0x8b00800b")
                    if dense:
                        rows.append(f"SDOV,POLL,case={name},index=1,lo=2587990,hi=2587992,status=0x8b00800b")
                    tick = release-10 if retire else 19994
                    rows.append(f"SDOV,POLL,case={name},index={1+int(dense)},lo={tick},hi={tick+2},status=0x800b000b")
                if on:
                    rows.append(f"TRC,{name},events={len(triples)},lost=0,full=0,control=0x09")
                    rows.extend("TE " + " ".join(triples[j:j+10]) for j in range(0, len(triples), 10))
            if consumer:
                omit = max(0, empties-512)
                rows[-1] += (f",checksum_bad=0,empty={empties},empty_omitted={omit},"
                             f"empty_omitted_count={2*omit}")
    terminal = (sd.RETIRE_END if retire else sd.END if watch else sd.JOIN_END if join or rsp else sd.WINDOW_END if window else
                sd.CADENCE_END if cadence or volume or extent else sd.END)
    return ("\n".join(rows + [terminal]) + "\n").encode()


def debug(body, kind=1):
    return b"PKT", b"U", bytes([kind]) + len(body).to_bytes(3, "big") + body


class FakeLink:
    timeout = 1

    def __init__(self, rom, output, fault=None):
        self.rom = rom
        self.output = output
        self.fault = fault
        self.frames = deque()
        self.writes = []
        self.aux = []
        self.staged = False
        self.synced = False
        self.volatile = {}
        self.closed = False
        self.released = False

    @contextmanager
    def session(self, name, **kwargs):
        assert kwargs["teardown_reboot"] is False and kwargs["preflight_ping"] is False
        assert kwargs["wait_timeout"] > 0 and kwargs["hold_timeout"] > 0
        try:
            yield SimpleNamespace(port="/dev/cu.usbserial-SC64TEST")
        finally:
            self.released = True

    @contextmanager
    def serial(self, port, timeout):
        assert not self.synced and port == "/dev/cu.usbserial-SC64TEST"
        try:
            yield self
        finally:
            self.closed = True

    def resync(self):
        assert not self.synced
        self.synced = True

    def _write_all(self, data):
        assert self.synced and not self.closed and not self.released
        assert data[:3] == b"CMD"
        code = data[3:4]
        arg, size = struct.unpack(">II", data[4:12])
        payload = data[12:]
        assert code in (b"v", b"V", b"c", b"m", b"M", b"X")
        assert not payload or code == b"M"
        self.writes.append((code, arg, size))
        result = b""
        if code == b"v":
            result = b"SCv2" if self.fault != "identifier" else b"NONE"
        elif code == b"V":
            result = struct.pack(">HHI", 2, 20, 2)
        elif code == b"c":
            value = runner.CONFIG[arg]
            if self.fault == "save_type" and arg == 6:
                value = 0
            result = struct.pack(">I", value)
        elif code == b"m":
            if arg >= runner.SAVE_REGION[0]:
                assert arg + size <= sum(runner.SAVE_REGION)
                result = (b"X" if self.staged and self.fault == "sram" else b"Z") * size
            elif arg in self.volatile or arg >= runner.FILL_LIMIT - 1024:
                result = self.volatile.get(arg, b"R" * size)
                assert len(result) == size
                if self.fault == "reuse_readback":
                    result = b"!" + result[1:]
            else:
                assert arg + size <= len(self.rom)
                result = self.rom[arg:arg+size]
                if self.staged and self.fault == "read_timeout":
                    return
                if self.fault == ("readback" if self.staged else "resident"):
                    result = b"?" + result[1:]
        elif code == b"M":
            assert self.aux == [runner.PING, runner.HALT]
            assert size == len(payload)
            if arg:
                self.volatile[arg] = payload
                self.frames.append((b"CMP", code, result))
                return
            assert not self.staged
            self.staged = True
            self.rom = payload
            if self.fault == "interrupt":
                raise KeyboardInterrupt
            if self.fault == "watchdog":
                raise SystemExit(143)
            if self.fault == "transport":
                raise OSError("lost link")
        elif code == b"X":
            self.aux.append(arg)
            if self.fault == "bad_echo" and arg == runner.HALT:
                arg = runner.PING
            if ((self.fault != "no_echo" or arg != runner.HALT) and
                    (self.fault != "no_ping" or arg != runner.PING)):
                self.frames.append((b"PKT", b"X", struct.pack(">I", arg)))
        self.frames.append((b"CMP", code, result))
        if code == b"X" and arg == runner.REBOOT:
            assert self.staged or self.volatile or self.aux == [runner.PING, runner.REBOOT]
            if self.fault == "header_only":
                self.frames.extend((debug(bytes(4), kind=5), debug(bytes(16), kind=3)))
                return
            self.frames.append(debug(b"Q8,END,pass=1,errors=0\n", kind=4))
            if self.fault == "silent":
                self.frames.append(debug(b"synthetic binary", kind=2))
                return
            for i in range(0, len(self.output), 29):
                self.frames.append(debug(self.output[i:i+29]))
            if self.fault == "late_crash":
                self.frames.append(debug(b"T64BENCH,CRASH,kind=cpu\n"))

    def _frame(self, deadline):
        if not self.frames:
            raise TimeoutError("no more packets")
        return self.frames.popleft()


class SamplePromptTest(unittest.TestCase):
    def test_any_reply_length_passes_but_errors_do_not(self):
        end = "TBDS,END,prompt=%d,steps=%d,stop=%d,bad=%d,drain=1,release=1\n"
        check = lambda text: runner.logs.verify("tinybrain-full-talk-s01", text.encode())["terminal"]
        for good in ((22, 9, 1, 0), (30, 98, 0, 0), (30, 99, 1, 0)):
            self.assertEqual(check(end % good), (end % good).strip())
        for bad in ("", end % (22, 9, 1, 1), end % (30, 100, 0, 0), "TBDS,FAIL,x\n" + end % (22, 9, 1, 0), 2 * (end % (22, 9, 1, 0))):
            with self.assertRaises(ValueError):
                check(bad or "TBDS,READY\n")


class RecordPageTest(unittest.TestCase):
    def test_page_is_polled_between_text_until_the_end_line(self):
        fixture = "tinybrain-full-quick-a"
        tag, end = runner.logs.PLAIN_GUESTS[fixture][0].encode(), runner.logs.terminals(fixture)[0].encode()

        class Link:
            timeout, polls, frames = 1, 0, deque([debug(tag + b",READY,aux=" + tag.hex().encode() + b"\n")])

            def _write_all(self, raw):
                code, arg, size = raw[3:4], *struct.unpack(">II", raw[4:12])
                self.frames.append((b"CMP", code, b"" if code == b"X" else bytes([self.polls]) * size))
                if code == b"X":
                    self.frames.append((b"PKT", b"X", struct.pack(">I", arg)))
                    return
                assert code == b"m" and 0x05002000 <= arg and arg + size <= 0x05002800
                self.polls += 1
                if self.polls == 7:   # text arrives in the middle of the second page
                    self.frames.appendleft(debug(end + b"\n"))

            def _frame(self, deadline):
                return self.frames.popleft()

        wire = runner.Wire(Link(), io.BytesIO(), fixture)
        wire.listening, wire.trace = True, io.BytesIO()
        with patch.object(runner, "verify_log", side_effect=lambda _, text, **k: bytes(text)):
            self.assertTrue(wire.result(fixture, runner.time.monotonic() + 5).endswith(end + b"\n"))
        raw = wire.trace.getvalue()
        self.assertEqual(len(raw), 2 * (16 + 2048))
        self.assertEqual((raw[16], raw[2064 + 16]), (0, 5))


def placement_fixture(synthetic=False, crossed=False, factor=False):
    sd, place = runner.logs.q8_sd_log, runner.logs.q8_sd_place
    lines = [sd.BOOT, sd.EXTENT_PLAN, sd.WINDOW]
    if factor:
        lines.extend([place.FACTOR_PLACE, place.FACTOR_PLAN])
    else:
        lines.extend([place.CROSS_PLACE, place.CROSS_PLAN] if crossed else [place.PLAN])
    if synthetic:
        lines.extend(["SDOV,UNSUPPORTED,reason=sc64_signature", *[sd.RSP_RAW]*3,
                      sd.CACHE_SMOKE, runner.logs.q8_sd_duo.GATE_SMOKE, sd.RSP_SMOKE])
    else:
        lines.extend(["SDOV,SLICE_PREFLIGHT,offset=0,whole=1,checked=1",
                      "SDOV,SLICE_PREFLIGHT,offset=4896,whole=0,checked=1"])
    kind = "synthetic" if synthetic else "file"
    lines.append(f"SDOV,PLACE_LAYOUT,source={kind},code_a=0x800621a0,scale_a=0x800625a0,"
                 "code_b=0x80062de0,scale_b=0x800631e0,weights_a=0x801b0000,"
                 "weights_b=0x80416000,logits_a=0x8005d9e8,logits_b=0x8005f5e8")
    if not synthetic:
        lines.extend(["SDOV,PLACE_SOURCE,expert=0,offset=2448,lba=12448,sectors=2448",
                      "SDOV,PLACE_SOURCE,expert=1,offset=4896,lba=14896,sectors=2448"])
    lines.append(place.PREP)
    stamp = sd.MASK-7
    for name in (place.FACTOR_NAMES if factor else place.CROSS_NAMES if crossed else place.NAMES):
        swap = int(name.startswith("swap"))
        cross = int(name.startswith("cross"))
        lines.append(f"SDOV,PLACE_CASE,case={name},swap={swap},bands=24,calls=384")
        if crossed:
            lines.append(f"SDOV,CROSS_CASE,case={name},cross={cross}")
        if factor:
            lines.append(f"SDOV,FACTOR_CASE,case={name},codes={name[0]},scales={name[1]}")
        for expert in range(2):
            slot = expert ^ swap
            operand = "ab"[expert ^ cross]
            for band in range(16, 28):
                extra = dict(aa=0, ab=1, ba=2, bb=5)[name[:2]] if factor else 0
                end = (stamp+20+(slot ^ cross)*4+extra) & sd.MASK
                suffix = f",input={operand}" if crossed else ""
                if factor:
                    suffix = f",codes={name[0]},scales={name[1]}"
                lines.append(f"SDOV,PLACE_BAND,case={name},expert={expert},band={band},slot={slot},"
                             f"lo={stamp},hi={end},winner={band+cross},bad=0{suffix}")
                stamp = end+1
        lines.append(f"SDOV,PLACE_END,case={name},operand_bad=0,logit_bad=0,payload_bad=0,"
                     "guard_bad=0,pi_idle=1,errors=0")
    if crossed:
        for w in "ab":
            for i in "ab":
                lines.append(f"SDOV,CROSS_CLASS,weights={w},input={i},codes=512,code_zero=32,scales=16,"
                             "scale_zero=1,scale_pow2=1,dots=12288,dot_zero=768,dot_pow2=12,"
                             "weight_pow2=1,mul_zero=768,mul_pow2=2,term_zero=768,term_pow2=1,"
                             "acc_zero=3,logit_zero=1")
    if factor:
        for source in "ab":
            nz = 512 if source == "b" else 0
            lines.append(f"SDOV,UPSTREAM,source={source},rows=512,gate_nonzero={nz},up_nonzero=512,"
                         f"cutoff_negative=0,gated_nonzero={nz},code_nonzero={nz},"
                         f"scale_nonzero={nz//32},cutoff_with_up=0")
        for w in "ab":
            for c, s in ("aa", "ab", "ba", "bb"):
                dot, mul = 12288*int(c == "a"), 12288*int(s == "a")
                z = max(dot, mul)
                lines.append(f"SDOV,FACTOR_CLASS,weights={w},codes={c},scales={s},code_count=512,"
                             f"code_zero={dot//24},scale_count=16,scale_zero={mul//768},scale_pow2=0,"
                             f"dots=12288,dot_zero={dot},dot_pow2=0,weight_pow2=0,mul_zero={mul},"
                             f"mul_pow2=0,term_zero={z},term_pow2=0,acc_zero={z},logit_zero={z//16}")
    if synthetic:
        lines.append(f"SDOV,PLACE_SMOKE,cases={8 if factor else 4},errors=0")
    lines.append(sd.FALLBACK if synthetic else sd.END if factor else sd.JOIN_END)
    return ("\n".join(lines)+"\n").encode()


TABLE_OWNERS = {"3222": ("A0","A1","B1","D0","D1","C0","C1","A2","B0"),
                "3320": ("A0","C0","B0","A1","A2","C1","B1","B2"),
                "2222": ("A0","A1","B0","B1","C0","C1","D0","D1")}


def handoff_rows(name, origin, end, demand, first):
    """Synthetic arms including a wrapping demand interval."""
    h = runner.logs.q8_handoff_log
    n = h.depth(name)
    prefix = "SDOV,HANDOFF_"
    def landing(phase):
        want = "poison" if not n or phase == "pre" else "file"
        for i in range(8):
            yield (f"{prefix}LANDING,case={name},phase={phase},slot={i},cart={0x3700000+131072*i:#010x},"
                   f"bytes=131072,expect={want},bad=0,guard=0,ok=1")
    def permanent(phase):
        if name in h.TABLE_NAMES:
            yield (f"{prefix}PERMANENT,case={name},phase={phase},owner=B0,cart=0x02e60000,"
                   "bytes=131072,bad=0,guard_lo=0,guard_hi=0,ok=1")
    yield from landing("pre")
    yield from permanent("pre")
    post = origin-2252200
    start = post-20
    pi = []
    for i,(band,addr,dram,size) in enumerate(runner.logs.q8_window_log.fragments()):
        at = post + (20 if i<29 else 1610490)+10*i
        if i == 28:
            first_done = at+6
        pi.append(f"{prefix}PI,case={name},id={i},band={band},cart={addr},dram={dram+0x29800},bytes={size},"
                  f"launch_lo={at},len_lo={at+1},launch_hi={at+2},join_lo={at+5},status=0,join_hi={at+6}")
    gate = post+2252109
    yield (f"{prefix}TIMING,case={name},early_lo={start},stage_lo={start+1 if n else 0},"
           f"stage_hi={start+10 if n else 0},post_lo={post-4 if n else post},post_hi={post},"
           f"first_done={first_done},second_lo={post+1610483},second_done={at+6},router_lo={gate},"
           f"router_head={n},join_hi={gate+12},switch_lo={gate+13},switch_hi={gate+14},"
           f"demand_lo={origin},demand_hi={end},end_head={first},ok=1")
    if name in h.TABLE_NAMES:
        code = {"3222":437, "3320":460, "2222":312}[name[1:5]]
        ranks = 8 if name[0] == "a" else 14
        yield (f"SDOV,CHOICE,case={name},code={code},ranks={ranks},lo={gate+13},"
               f"hi={gate+14},mask=255")
    elif name in h.CHOICE_NAMES or name in h.RANGE_NAMES:
        code, mask = {"32":(425,31), "33":(450,63), "43":(575,127)}[name[1:3]]
        ranks = ((12 if code == 425 else 14) if name in h.RANGE_NAMES else
                 {"b":0, "r":8, "t":14}[name[0]])
        yield (f"SDOV,CHOICE,case={name},code={code},ranks={ranks},lo={gate+13},"
               f"hi={gate+14},mask={mask}")
    yield f"{prefix}POLLS,case={name},total={int(bool(n))},retained={int(bool(n))},head={n}"
    if n:
        yield f"{prefix}POLL,case={name},index=0,lo={gate+1},hi={gate+11},status=0x80080008,head=8"
    for line in demand:
        if line.startswith("SDOV,PUB,"):
            fields = dict(field.split("=") for field in line.split(",")[2:])
            a = int(fields["lo"])
            yield (f"{prefix}DEMAND,case={name},first={fields['first']},jobs={fields['jobs']},stage_lo={a},"
                   f"encode_hi={a+1},stage_hi={a+2},post_lo={a+2},post_hi={fields['hi']}")
        if line.startswith("SDOV,PI,"):
            p = dict(field.split("=") for field in line.split(",")[2:])
            addr = int(p["offset"])
            if addr >= 0x3700000 or name in h.TABLE_NAMES and 0x2e60000 <= addr < 0x2e80000:
                slot, local = divmod(addr-0x3700000,131072) if addr >= 0x3700000 else (8,addr-0x2e60000)
                page = (int(TABLE_OWNERS[name[1:5]][slot][1]) if name in h.TABLE_NAMES else
                        (0,0,1,2,1,2,3,1)[slot] if name in h.DEEP else slot//2)
                yield (f"{prefix}ROUTE,case={name},band={p['index']},part={p['part']},slot={slot},"
                       f"logical={page*131072+local},cart={addr},bytes={p['bytes']},ready_head=8")
    yield from pi
    yield f"{prefix}PI_CHECK,case={name},bytes={32*52224},bad=0,guard=0,ok=1"
    yield from landing("post")
    yield f"{prefix}GUARD,case={name},cart=0x036ffe00,bytes=512,bad=0,ok=1"
    yield from permanent("post")


def duo_fixture(sliced=False, alternate=False, gated=False, watch=False, order=False, active=False,
                release=False, bridge=False, bridge_head=17, mid=None, chain=False, slots=False, length=False,
                tile=False, probes=False, hot=False, partition=False, phase_cuts=False, balance=False, resident=False,
                all_hot=False, distinct=False, prefix=False, handoff=False, rank=False, depth_sweep=False,
                long_first=False, choice=False, range_release=False, table=False):
    """Synthetic complete USB stream, including wrap, empty polls and coalesced HEAD."""
    depth_sweep = depth_sweep or long_first or choice or range_release or table
    handoff = handoff or rank or depth_sweep
    resident = resident or prefix or handoff
    phase_cuts = phase_cuts or distinct
    partition = partition or phase_cuts or balance or resident
    tile = tile or probes or hot or partition or all_hot
    resident = resident or all_hot
    watch = watch or (partition and not (balance or resident))
    slots = slots or length or tile
    chain = chain or slots
    if chain:
        active = True
    coarse = watch and chain
    if mid:
        bridge, bridge_head = True, 12
    if release or bridge:
        watch = active = True
    sd, duo = runner.logs.q8_sd_log, runner.logs.q8_sd_duo
    layouts = duo.PHASE_CUTS if phase_cuts else duo.PARTITIONS
    if distinct:
        layouts = {key: duo.PHASE_CUTS[key] for key in ("k144", "k160")}
    if balance:
        layouts = {key: duo.CHAIN_CUTS[key] for key in ("hybrid", "k144", "k160")}
    if resident:
        layouts = {"k144": duo.CHAIN_CUTS["k144"]}
    rows = [sd.BOOT, sd.EXTENT_PLAN, sd.WINDOW, duo.PLAN,
            "SDOV,FILE,bundle=a,lba=6544,sectors=2448,offset=2448,cart=0x02000000,contiguous=1,block=1",
            "SDOV,FILE,bundle=b,lba=4096,sectors=2448,offset=0,cart=0x02140000,contiguous=1,block=1",
            "SDOV,DUO_ORACLE,equal_sectors=0,sectors=2448", "SDOV,EXTENT,kind=hybrid,jobs=11"]
    gated = gated or watch or order or active
    if gated:
        sliced = alternate = True
    b_lba = 8992 if alternate else 4096
    if sliced:
        rows[3:4] = [duo.SLICE_DUO_PLAN, duo.SLICE_PLAN,
                     f"SDOV,SLICE_PREFLIGHT,offset=0,whole={int(alternate)},checked=1"]
        if alternate:
            rows.insert(6, "SDOV,SLICE_PREFLIGHT,offset=4896,whole=0,checked=1")
            rows[-3] = rows[-3].replace("lba=4096", "lba=8992").replace("offset=0,", "offset=4896,")
        start = 0
        for job, n in enumerate((102,)+(256,)*8+(230, 68), 11):
            rows.insert(-2, f"SDOV,SLICE_ORACLE,job={job},first={start},sectors={n},equal=1,different={n-1}")
            start += n
        rows[-2] = "SDOV,DUO_ORACLE,equal_sectors=11,sectors=2448"
    if watch and not active:
        rows[3:5] = duo.WATCH_PLANS
    elif gated:
        rows[3:5] = duo.GATED_PLANS
    names = duo.WATCH_NAMES if watch else duo.GATED_NAMES if gated else duo.SLICE_NAMES if sliced else duo.NAMES
    if order or active:
        rows[3:6] = duo.LOOK_PLANS if active else duo.ORDER_PLANS
        names = duo.LOOK_NAMES if active else duo.ORDER_NAMES
        if active:
            rows[2] = "SDOV,WINDOW,offset=4896,sectors=2448"
            rows[7:9] = ["SDOV,SLICE_PREFLIGHT,offset=7344,whole=0,checked=1"]
            rows[8] = rows[8].replace("6544", "8992").replace("offset=2448", "offset=4896")
            rows[9] = rows[9].replace("8992", "11440").replace("offset=4896", "offset=7344")
            if watch and not chain:
                rows[3:7] = duo.LOOK_WATCH_PLANS
                names = duo.LOOK_WATCH_NAMES
                if release:
                    rows[3:8] = duo.TAIL_PLANS
                    names = duo.TAIL_NAMES
                if bridge:
                    rows[3:8] = duo.BRIDGE_PLANS
                    names = duo.BRIDGE_NAMES
                if mid:
                    rows[3:9] = duo.MID_PLANS
                    names = duo.MID_NAMES
        rows = [s.replace("cart=0x02140000", "cart=0x02000000") for s in rows]
        rows.append("SDOV,ORDER_LAYOUT,ram0=0xa01b0000,ram1=0xa0416000,code0=0x800a41a0,"
                    "scale0=0x800a45a0,code1=0x800a4de0,scale1=0x800a51e0")
        if watch:
            rows[-1] = ("SDOV,ORDER_LAYOUT,ram0=0xa01b0000,ram1=0xa0416000,code0=0x800a61a0,"
                        "scale0=0x800a65a0,code1=0x800a6de0,scale1=0x800a71e0")
    if mid:
        rows[-1] = rows[-1].replace("0x800a6", "0x800a8").replace("0x800a7", "0x800a9")
    if chain:
        names = duo.CHAIN_NAMES
        file_a, file_b = rows[8:10]
        rows = rows[:3] + [duo.CHAIN_PLAN, "SDOV,CHAIN_PREFLIGHT,a_offset=4896,b_offset=7344,"
                           "a_lba=8992,b_lba=11440,whole=0,checked=1", file_a, file_b,
                           file_a.replace("bundle=a", "bundle=c"), file_b.replace("bundle=b", "bundle=d")]
        def check_hot(name, phase):
            for j, cart in enumerate(duo.HOT_BASES):
                rows.append(f"SDOV,HOT_CHECK,case={name},phase={phase},ordinal={j},source={'abab'[j]},"
                            f"lba={8992+2448*(j%2)},cart={cart:#010x},sectors=2448,"
                            "bytes_bad=0,guard_bad=0,cart_guard_bad=0,ok=1")

        if all_hot:
            rows[4] = ("SDOV,HOT_PREFLIGHT,a_offset=4896,b_offset=7344,a_lba=8992,b_lba=11440,"
                       "sectors=2448,contiguous=1,block=1")
            for j, cart in enumerate(duo.HOT_BASES):
                rows[5+j] = rows[5+j].replace("0x02000000", f"{cart:#010x}")
        if distinct:
            rows[2] = "SDOV,WINDOW,offset=9792,sectors=2448"
            rows = rows[:4]
            for i in range(3):
                rows.append(f"SDOV,CHAIN_DISTINCT_PREFLIGHT,from={'cde'[i]},to={'def'[i]},"
                            f"from_lba={24000+3000*i},to_lba={27000+3000*i},whole=0,checked=1")
            for i, label in enumerate("cdef"):
                rows.append(f"SDOV,FILE,bundle={label},lba={24000+3000*i},sectors=2448,"
                            f"offset={9792+2448*i},cart=0x02000000,contiguous=1,block=1")
            for i in range(3):
                for kind, cuts in layouts.items():
                    first = 0
                    for job, n in enumerate(cuts, (i+1)*10):
                        rows.append(f"SDOV,SLICE_ORACLE,from={'cde'[i]},to={'def'[i]},kind={kind},"
                                    f"job={job},first={first},sectors={n},equal={i},different={n-i}")
                        first += n
        for kind, cuts in (() if all_hot or distinct else layouts.items() if partition else [("", duo.SECTORS)]):
            label = f"kind={kind}," if kind else ""
            first = 0
            for job, n in enumerate(cuts, len(cuts)):
                equal = int(not partition)
                rows.append(f"SDOV,SLICE_ORACLE,{label}job={job},first={first},sectors={n},"
                            f"equal={equal},different={n-equal}")
                first += n
        if not partition and not all_hot:
            rows.append("SDOV,EXTENT,kind=hybrid,jobs=11")
        for j in range(4):
            code = (0x802541a0 if handoff and watch else 0x802501a0 if handoff else
                    duo.PREFIX_CODE if prefix else duo.ALL_HOT_CODE if all_hot else
                    duo.RESIDENT_WATCH_CODE if resident and watch else
                    duo.RESIDENT_CODE if resident else duo.BALANCE_CODE if balance else
                    duo.DISTINCT_CODE if distinct else duo.PARTITION_CODE if partition else duo.CHAIN_PROBE_CODE if probes else
                    duo.CHAIN_TILE_WATCH_CODE if tile and coarse else
                    duo.CHAIN_TILE_CODE if tile else 0x800ac1a0 if slots else
                    0x800aa1a0 if coarse else 0x800a81a0)+j*0xc40
            ram = 0 if slots else 0xa01b0000+j*0x133000
            rows.append(f"SDOV,CHAIN_LAYOUT,ordinal={j},ram={ram:#x},"
                        f"code={code:#x},scale={code+1024:#x}")
        if hot:
            names = duo.CHAIN_HOT_NAMES
            rows[5:9] = [file_b.replace("bundle=b", "bundle=a").replace("0x02000000", "0x02400000"),
                         file_a.replace("bundle=a", "bundle=b"), file_b.replace("bundle=b", "bundle=c"),
                         file_a.replace("bundle=a", "bundle=d")]
            rows[3:4] = duo.CHAIN_HOT_PLANS
        elif all_hot:
            names = duo.RESIDENT_NAMES
            rows[3:4] = duo.ALL_HOT_PLANS
            check_hot("stage", "load")
        elif handoff:
            h = runner.logs.q8_handoff_log
            names = h.RANK_NAMES if rank else h.NAMES
            lengths = "40/38/38/38/36/36/38/38/38/40" if rank else "40/40/36/36/40/40"
            if depth_sweep:
                names = h.DEPTH_NAMES
                lengths = "36/35/34/33/34/35/35/34/33/34/35/36"
            if long_first:
                names = h.LONG_NAMES
                lengths = "34/34/33/33/35/35/35/35/33/33/34/34"
            if choice:
                names = h.CHOICE_NAMES
                lengths = "34/34/34/33/33/33/33/33/33/34/34/34"
            if range_release:
                names = h.RANGE_NAMES
                lengths = "33/33/35/35/34/34/34/34/35/35/33/33"
            if table:
                names = h.TABLE_NAMES
                lengths = "31/31/32/32/32/32/32/32/32/32/31/31"
            if watch:
                names = h.WATCH_NAMES
                lengths += "/" + lengths
            rows = [r.replace("0x02000000", "0x02d20000") for r in rows]
            rows[3:4] = [r.replace("/".join(duo.PREFIX_NAMES), "/".join(names)).replace(
                "40/39/39/40", lengths).replace("0x80039400", "0x8003d600" if table else "0x80039400")
                         for r in duo.PREFIX_PLANS[:-1]]+(
                    list(h.TABLE_PLANS) if table else list(h.RANGE_PLANS) if range_release else
                    list(h.CHOICE_PLANS) if choice else list(h.LONG_PLANS) if long_first else
                    list(h.DEPTH_PLANS) if depth_sweep else
                    list(h.WATCH_PLANS) if watch else list(h.RANK_PLANS) if rank else [h.PLAN])
            if watch:
                rows[3] = rows[3].replace("recorder=off","recorder=0101010101/1010101010")
            if table:
                for layout, owners in TABLE_OWNERS.items():
                    for i, owner in enumerate(owners[:8]):
                        off = (7344 if owner[0] in "BD" else 4896)+int(owner[1])*256
                        rows.insert(-4, f"SDOV,HANDOFF_PAGE,layout={layout},slot={i},owner={owner},"
                                    f"file_sector={off},lba={4096+off},cart={0x3700000+i*131072:#010x},sectors=256")
            else:
                for i, off in enumerate(h.DEPTH_OFFSETS if depth_sweep else h.OFFSETS):
                    rows.insert(-4, f"SDOV,HANDOFF_PAGE,slot={i},file_sector={off},lba={4096+off},"
                                f"cart={0x3700000+i*131072},sectors=256")
        elif prefix:
            names = duo.PREFIX_NAMES
            rows[3:4] = duo.PREFIX_PLANS
        elif resident and watch:
            names = duo.RESIDENT_WATCH_NAMES
            rows[3:4] = duo.RESIDENT_WATCH_PLANS
        elif resident:
            names = duo.RESIDENT_NAMES
            rows[3:4] = duo.RESIDENT_PLANS
        elif balance:
            names = duo.BALANCE_NAMES
            rows[3:4] = duo.BALANCE_PLANS
        elif distinct:
            names = duo.DISTINCT_NAMES
            rows[3:4] = duo.DISTINCT_PLANS
        elif partition:
            names = duo.PHASE_NAMES if phase_cuts else duo.PARTITION_NAMES
            rows[3:4] = duo.PHASE_PLANS if phase_cuts else duo.PARTITION_PLANS
        elif probes:
            names = duo.CHAIN_PROBE_NAMES
            rows[3:4] = duo.CHAIN_PROBE_PLANS
        elif coarse and tile:
            names = duo.CHAIN_TILE_WATCH_NAMES
            rows[3:4] = duo.CHAIN_TILE_WATCH_PLANS
        elif coarse:
            names = duo.CHAIN_WATCH_NAMES
            rows[3:4] = duo.CHAIN_WATCH_PLANS
        elif tile:
            names = duo.CHAIN_TILE_NAMES
            rows[3:4] = duo.CHAIN_TILE_PLANS
        elif length:
            names = duo.CHAIN_LENGTH_NAMES
            rows[3:4] = duo.CHAIN_LENGTH_PLANS
        elif slots:
            names = duo.CHAIN_SLOTS_NAMES
            rows[3:4] = duo.CHAIN_SLOTS_PLANS
    for case_no, name in enumerate(names):
        pinned = prefix and case_no in (1, 2)
        used = h.hot(name) if handoff else (0,0,0,0)
        indices = (1, 0) if hot or name.startswith("reverse") else (0, 1)
        if chain:
            indices *= 2
        if length:
            count = duo.CHAIN_LENGTHS[case_no]
            indices = indices[:count]
            rows.append(f"SDOV,CHAIN_LENGTH,case={name},experts={count},jobs={11*count},"
                        f"bands={28*count},pi={37*count},calls={576*count}")
        if order:
            for j, src in enumerate(indices):
                rows.append(f"SDOV,ORDER_SRC,case={name},ordinal={j},source={'ab'[src]},"
                            f"offset={2448*(src+1)},lba={6544+2448*src},"
                            f"ram={(0xa01b0000, 0xa0416000)[j]:#010x},cart=0x02000000")
        events = [(-75, 4, 0x6201)]
        key = f"case={name},bg=0"
        jobs = 11
        retire_band = 13
        if partition:
            kind = "k144" if resident else duo.BALANCE_KIND[name[0]] if balance else name[:-1].removesuffix("_")
            cuts = layouts[kind]
            jobs = len(cuts)
            retire_band = 14 if sum(cuts[:6]) > 1428 else 13
            rows.append(f"SDOV,EXTENT,kind={kind},jobs={jobs}")
            spec = (f"CHAIN_PHASE,case={name},kind={kind},k={cuts[0]},tail={cuts[-1]}" if phase_cuts
                    else f"CHAIN_PARTITION,case={name},kind={kind}")
            if balance:
                spec = f"CHAIN_BALANCE,case={name},kind={kind},block={case_no//6},parts={duo.BALANCE_PARTS[kind]}"
            total = h.depth(name)+40-sum(used) if handoff else 4*jobs-int(pinned)
            rows.append(f"SDOV,{spec},jobs={jobs},total_jobs={total},"
                        f"head={jobs-2},prefix_jobs=6,prefix_sectors={sum(cuts[:6])},tail_jobs={jobs-6}")
        if slots:
            small = length or tile or name.startswith("slots")
            num, capacity = (2, 52224) if small else (4, 1253376)
            addresses = [(0xa0400000 if handoff else 0xa01b0000)+j*(0xe000 if small else 0x134000) for j in range(num)]
            rows.append(f"SDOV,CHAIN_BUFFERS,case={name},mode={'slots' if small else 'full'},count={num},"
                        f"bytes={capacity},total={num*capacity},oracle=1253376")
            for j, addr in enumerate(addresses):
                rows.append(f"SDOV,CHAIN_BUFFER,case={name},index={j},ram={addr:#x},bytes={capacity}")
            destinations = []
        policy = "single" if gated else name[:-1]
        single = policy == "single"
        if all_hot:
            check_hot(name, "before")
        for bundle, source in (() if all_hot else (("a", 6545), ("b", b_lba+1))):
            if bundle == "b" and single:
                continue
            if order:
                source = 6545+2448*indices[0]
            if active:
                source = 8993
            if hot:
                bundle = "b"
            if distinct:
                bundle, source = "c", 24001
            rows.append(f"SDOV,PREFILL,case={name},bundle={bundle},source_lba={source},sectors=2448,"
                        "chunk=128,tail=16,reads=20,bad=0,ok=1")
        if hot:
            for phase in ("before", "after"):
                rows.append(f"SDOV,HOT_CHECK,case={name},phase={phase},ordinal=0,source=b,lba=11440,"
                            "cart=0x02400000,sectors=2448,bytes_bad=0,guard_bad=0,ok=1")
        origin = 2**32-240
        t = origin
        look = tile or not name.startswith("serial")
        acts = []
        if prefix:
            page_check = (f"SDOV,PREFIX_CHECK,case={name},phase={{}},ordinal=0,source=a,"
                          "lba=8992,cart=0x02200000,sectors=256,bytes_bad=0,guard_bad=0,ok=1")
            rows.append(page_check.format("before"))
        if resident:
            early_index = len(rows)
            mode = "resident" if prefix or handoff else name[:-1]
            kernel = origin-2300000 if handoff else origin-50
            rows.append(f"SDOV,CHAIN_KERNEL,case={name},mode={mode},lo={kernel},hi={kernel+40},total=40")
        if tile:
            mode = "tile" if hot or probes or partition or all_hot else name[:-1]
            early = 2192 if mode == "tile" else 0
            rows.append(f"SDOV,CHAIN_TILE,case={name},mode={mode},launches=2304,reads=2304,"
                        f"early={early},fills=112,drains=112,ok=1")
        enabled = bool(mid) or (bridge and name.startswith("bridge"))
        hit = enabled and bridge_head >= 12
        rows.append(f"SDOV,CASE,{key},full=0,look={int(look)},start={origin}")
        polls = 0
        head = sent = h.depth(name) if handoff else 0

        def step(n=1):
            nonlocal t
            t += n
            return t & sd.MASK

        releases, ends = [], []

        def publish(jobs=11, at=0, ack=0):
            nonlocal sent
            releases.append(f"SDOV,CHAIN_RELEASE,case={name},first={sent},jobs={jobs},"
                            f"band={at},head={head},ack={ack}")
            rows.append(f"SDOV,PUB,{key},first={sent},jobs={jobs},lo={step()},hi={step(3)}")
            sent += jobs

        def poll(value):
            nonlocal polls, head
            if watch:
                for _ in range(head, value):
                    step(90 if coarse else 6)
                    if coarse:
                        events.extend([(t-origin-60, 5, 1), (t-origin-60, 5, 3),
                                       (t-origin-20, 5, 2), (t-origin-20, 5, 0)])
                    else:
                        events.extend([(t-origin-4, 5, 3), (t-origin-1, 5, 0)])
            status = 0x80000000 | (value << 16) | sent
            rows.append(f"SDOV,HEAD,{key},first={head},jobs={value-head},lo={step()},hi={step(2)},"
                        f"head={value},sent={sent},status={status:#x},ok=1")
            head = value
            polls += 1

        def parts(base):
            for band, size in enumerate(sd.SIZES):
                start = base + sum(sd.SIZES[:band])
                end = start+size
                cut = min(end, (start//sd.PAGE+1)*sd.PAGE)
                yield [(start, cut-start)] + ([(cut, end-cut)] if cut < end else [])

        if pinned:
            publish(9)
        elif used[0]:
            publish(jobs-used[0], ack=256*used[0])
        elif not hot and not all_hot:
            publish(jobs)
            poll(head)
            poll(sent-2)
        trigger = dict(early=0, head=1, drain=28, dual=0, single=13 if look else 14)[policy]
        tail_band = 27 if look else 28
        if release:
            minimum = duo.TAIL_MIN[case_no]
            tail_band = 28 if minimum else 27
        def frontier(i):
            if (table or range_release and name.startswith("r")) and i < 13:
                return sent-2
            if pinned and i == 0:
                return int(polls > 0)
            if probes and 69 <= i < 102:
                return 36 if i < 89 else 41
            if bridge and 13 <= i < 27:
                return bridge_head
            if mid and 27 <= i < 33:
                return 15 if mid == "ordinary" else 14
            return sent

        late = False
        hooks, not_carried = [], set()
        bases = (sd.BASE,)*len(indices) if single else duo.CART
        if handoff:
            bases = (0x02d20000,)*4
        if all_hot:
            bases = tuple(a-sd.BASE for a in duo.HOT_BASES)
        if hot:
            bases = (duo.HOT_CART,) + bases[1:]
            post_band = 0 if name.startswith("early") else 28
        for j, base in enumerate(bases):
            plan = list(parts(base))
            if pinned and j == 0:
                plan = [[(0x02200000+addr-base if addr-base < 131072 else addr, size)
                         for addr, size in row] for row in plan]
            if used[j]:
                def resolve(addr):
                    page, inner = divmod(addr-base, 131072)
                    if page >= used[j]:
                        return addr
                    if table:
                        slot = TABLE_OWNERS[name[1:5]].index("ABCD"[j]+str(page))
                        return (0x2e60000 if slot == 8 else 0x3700000+131072*slot)+inner
                    slot = ((0,2,3,6),(1,4,5))[j][page] if depth_sweep else 2*page+j
                    return 0x3700000+131072*slot+inner
                plan = [[(resolve(addr), size) for addr, size in row] for row in plan]
            def first_piece(band):
                # All eligible in this synthetic sweep. Fixed physical page cuts.
                selected = (long_first and name.startswith("l") or
                            table and (j == 3 or j > 0 and name.startswith("b")) or
                            range_release and j >= (2 if name[1:3] == "32" else 1) or
                            choice and (name[0] == "t" and j > 0 or name[0] == "r" and j == 3))
                return int(selected and band in (5,10,15,18,22))
            for b, chunks in enumerate(plan):
                i = b+28*j
                if slots:
                    dest = addresses[i%2] if small else addresses[j]+sum(sd.SIZES[:b])
                    for part in ([1,0] if first_piece(b) else range(len(chunks))):
                        addr, n = chunks[part]
                        destinations.append(f"SDOV,CHAIN_DEST,case={name},kind=pi,band={i},part={part},"
                                            f"ram={dest+sum(sz for _, sz in chunks[:part]):#x},bytes={n}")
                    destinations.append(f"SDOV,CHAIN_DEST,case={name},kind=rsp,band={i},part=0,"
                                        f"ram={dest:#x},bytes={sd.SIZES[b]}")
                if hot and i == 28:
                    cold_start = step()
                if hot and i == post_band:
                    post_lo = (t+1) & sd.MASK
                    publish(11, i, 2448 if i else 0)
                    post_hi = t & sd.MASK
                    if i:
                        poll(9)
                if chain and not all_hot and not (hot and j == 0):
                    if j == 2 and b == 0 and name.startswith("pair"):
                        publish(11, i, 2448)
                        poll(33)
                    elif j+1 < len(indices) and (j != 1 or not name.startswith("pair")):
                        if b == retire_band:
                            publish(6-used[j+1], i, 102*(b+1))
                        if b == 27:
                            publish(jobs-6, i, 2448)
                elif not hot and not all_hot and i == trigger:
                    dispatch = head
                    publish(6 if single else 11)
                    if j:
                        poll(22)
                if release and i == 27:
                    eligible = step()
                if not chain and single and i == tail_band:
                    if release:
                        published_at = step(minimum) if minimum else eligible
                    publish(5)
                for k, (address, n) in enumerate(chunks):
                    if look and (b or (i == 28 and hit)) and k == first_piece(b) and not (i == 34 and late) and i not in not_carried:
                        continue
                    rows.append(f"SDOV,PI,{key},kind=expert,index={i},part={k},offset={address},"
                                f"bytes={n},start={step()},end={step(10)}")
                    if head < sent:
                        poll(frontier(i-1) if (mid and i == 33) or (probes and i in (89, 102)) else frontier(i))
                if i == 27:
                    before_head = head
                carry = look and (b < 27 or (i == 27 and hit))
                if probes and i in (89, 102):
                    rsp_start, hook_lo = step(), step(20)
                    enabled = name.startswith("all") or (name.startswith("one") and i == 89)
                    old = head
                    outcome = ("off" if not enabled else "busy" if name == "one4" else
                               "miss" if name == "all3" and i == 102 else "hit")
                    carry = outcome == "hit"
                    head_lo = head_hi = lo = issued = hi = 0
                    if outcome in ("hit", "miss"):
                        poll(old + int(carry))
                        head_hi = t & sd.MASK
                        head_lo = (t-2) & sd.MASK
                    if carry:
                        lo, issued, hi = step(), step(), step()
                    else:
                        not_carried.add(i+1)
                    hooks.append(f"SDOV,CHAIN_PROBE,case={name},from={i},to={i+1},tile={12 if i==89 else 6},"
                                 f"required={old+1},sent={sent},head0={old},head1={head},"
                                 f"status={int(outcome=='busy')},result={outcome},lo={hook_lo},hi={step()},"
                                 f"head_lo={head_lo},head_hi={head_hi},launch_lo={lo},len={issued},launch_hi={hi}")
                elif mid and i == 33 and head < 15:
                    rsp_start = step()
                    hook_lo = step(20)
                    probe_on = name.startswith("mid")
                    busy = probe_on and mid == "busy"
                    polled = probe_on and not busy
                    if polled:
                        poll(15 if mid == "hit" else 14)
                    carry = head >= 15
                    late = not carry
                    if carry:
                        lo, issued, hi = step(), step(), step()
                    checkpoint = (f"enabled={int(probe_on)},candidate=1,polled={int(polled)},"
                                  f"launched={int(carry)},head0=14,head1={head},sent=22,"
                                  f"pi_status={int(busy)},lo={hook_lo},hi={step()}")
                else:
                    if mid and i == 33:
                        checkpoint = (f"enabled={int(name.startswith('mid'))},candidate=0,polled=0,"
                                      "launched=0,head0=15,head1=15,sent=22,pi_status=0,lo=0,hi=0")
                    if carry:
                        lo, issued, hi = step(), step(), step()
                    rsp_start = step()
                role = "gate" if b < 8 else "up" if b < 16 else "down"
                prepared = (order or active or name.startswith("gated")) and role == "down"
                winner = 28*indices[j]+b+int(prepared)
                source = (",input=gated" if prepared else ",input=base") if gated else ""
                rows.append(f"SDOV,RSP,{key},band={i},role={role},offset={sum(sd.SIZES[:b])},"
                            f"bytes={sd.SIZES[b]},calls={24 if b<16 else 16},lo={rsp_start},"
                            f"hi={step(90)},winner={winner},bad=0{source}")
                if resident and (prefix or handoff or name.startswith("resident")) and b == 0:
                    acts.append(f"SDOV,CHAIN_ACT,case={name},ordinal={j},kind=base,"
                                f"lo={(t-80)&sd.MASK},hi={(t-70)&sd.MASK},bytes=1536")
                if i == 27:
                    a_end = t & sd.MASK
                if b == 27:
                    ends.append(t & sd.MASK)
                if carry:
                    part = first_piece((b+1) % 28)
                    addr, n = plan[(b+1) % 28][part]
                    wait, end = step(), step()
                    rows.append(f"SDOV,PI,{key},kind=expert,index={i+1},part={part},offset={addr},"
                                f"bytes={n},start={issued},end={end}")
                    rows.append(f"SDOV,RSP_LOOK,case={name},from={i},to={i+1},offset={addr},bytes={n},"
                                f"launch_lo={lo},len={issued},launch_hi={hi},join_lo={wait},"
                                f"join_hi={end},status=0,ok=1")
                if head < sent:
                    poll(frontier(i))
                if b == 15 and (order or active or name.startswith("gated")):
                    rows.append(f"SDOV,GATE,case={name},expert={j},after={i},before={i+1},"
                                f"lo={step()},hi={step(27+j)},inputs=512,blocks=16,sp_bytes=1024,bad=0")
                    if resident and (prefix or handoff or name.startswith("resident")):
                        acts.append(f"SDOV,CHAIN_ACT,case={name},ordinal={j},kind=down,"
                                    f"lo={(t-9)&sd.MASK},hi={(t-2)&sd.MASK},bytes=1024")
        if chain:
            rows.extend(acts)
            rows.extend(hooks)
            if slots:
                rows.extend(destinations)
            if all_hot:
                for j, cart in enumerate(duo.HOT_BASES):
                    rows.append(f"SDOV,CHAIN_HOT_END,case={name},ordinal={j},source={'abab'[j]},"
                                f"cart={cart:#010x},end={ends[j]}")
            rows.extend(releases)
            for j, src in enumerate(indices):
                win = bytes(28*src+b+int(b >= 16) for b in range(28)).hex()
                letter = "cdef"[j] if distinct else "ab"[src]
                label = f"case={name},ordinal={j},source={letter}"
                rows.append(f"SDOV,UPSTREAM,{label},rows=512,gate_nonzero=512,up_nonzero=512,"
                            "cutoff_negative=10,gated_nonzero=502,code_nonzero=250,"
                            "scale_nonzero=16,cutoff_with_up=10")
                rows.append(f"SDOV,CHAIN_EXPERT,{label},end={ends[j]},bytes_bad=0,guard_bad=0,"
                            f"rsp_bad=0,winners={win},repeat_bad=0")
            if slots and small:
                for j in range(2):
                    rows.append(f"SDOV,SLOT_CHECK,case={name},slot={j},band={len(indices)*28-2+j},"
                                f"tail_band={len(indices)*28-14+j},"
                                "retained_bad=0,tail_bad=0,guard_bad=0")
            if hot:
                rows.append(f"SDOV,CHAIN_HOT,case={name},mode={name[:-1]},hot_start={origin},hot_end={a_end},"
                            f"cold_start={cold_start},cold_end={t & sd.MASK},post_band={post_band},"
                            f"post_lo={post_lo},post_hi={post_hi},hot_pi=37,cold_pi=111")
            if all_hot:
                check_hot(name, "after")
            if prefix:
                rows.append(page_check.format("after"))
            if handoff:
                rows[early_index:early_index] = handoff_rows(name, origin, t & sd.MASK, rows[early_index:], head)
            rows.append(f"SDOV,CASE_END,{key},end={t & sd.MASK},issue={3*len(releases)},observe={2*polls},"
                        f"total={t-origin},polls={polls},sd_bad=0,pi_bad=0,disarmed=1,overflow=0,errors=0,rsp_bad=0")
            if coarse:
                on = 1 if partition and not resident else (case_no & 1) ^ (case_no >> 2)
                events.append((t-origin+75, 4, 0x6202))
                arm_origin = origin
                if handoff:
                    on = (case_no & 1) ^ (case_no // 10)
                    arm_origin -= 2252220
                    early_states = [(j*262000+dt, 5, v) for j in range(8)
                                    for dt,v in ((1000,1),(1000,3),(261900,2),(261900,0))]
                    events = events[:1]+early_states+[(ts+2252220,k,v) for ts,k,v in events[1:]]
                prev, triples = 0, []
                for ts, kind, value in events:
                    tick = round((ts+80)/15)
                    while tick-prev >= 8176:
                        triples.append("0:8176:0")
                        prev += 8176
                    triples.append(f"{kind}:{tick-prev}:{value}")
                    prev = tick
                reg = 0x8800 + 2*len(triples) if on else 0
                rows.extend([f"SDOV,CHAIN_WATCH,case={name},on={on},band=0,head=0,sent=0,pi_status=0,"
                             f"vi_in=124,vi_out=455,arm_lo={arm_origin-160},arm_hi={arm_origin-120},"
                             f"reg={reg:#06x},stable={on},clear=1,fast_raw=0x5b060002,fast_ok=1,min_words=2,sampled=1",
                             f"MARK,{name},tag=0x6201,lo={arm_origin-93},hi={arm_origin-52}",
                             f"MARK,{name},tag=0x6202,lo={step(53)},hi={step(45)}"])
                if on:
                    rows.append(f"TRC,{name},events={len(triples)},lost=0,full=0,control=0x0b")
                    rows.extend("TE " + " ".join(triples[j:j+10]) for j in range(0, len(triples), 10))
            continue
        if sliced:
            ack = f"first_ack=1428,tail_band={tail_band},tail_head=17,tail_ack=2448" if single else (
                "first_ack=0,tail_band=0,tail_head=9,tail_ack=0")
            if bridge:
                ack = ack.replace("tail_head=17", f"tail_head={bridge_head}")
            rows.append(f"SDOV,SLICE,case={name},policy={policy},first_band={trigger},first_head={dispatch},{ack}")
        if bridge:
            rows.append(f"SDOV,BRIDGE,case={name},enabled={int(enabled)},hit={int(hit)},head={before_head},"
                        f"sent=22,a_acked=2448,b_bytes={52224 if hit else 0}")
        if mid:
            rows.append(f"SDOV,MID,case={name},{checkpoint}")
        if release:
            rows.append(f"SDOV,TAIL_RELEASE,case={name},min_count={minimum},eligible_band=27,"
                        f"eligible_count={eligible},deferred={int(bool(minimum))},"
                        f"last_band={27 if minimum else -1},last_count={eligible if minimum else 0},"
                        f"release_band={tail_band},release_count={published_at},idle_waits=0,idle_ticks=0")
        rows.append(f"SDOV,DUO,case={name},policy={policy},dispatch_band={trigger},dispatch_head={dispatch},"
                    f"a_end={a_end},bands=56,pi=74,calls=1152,a_bad=0,b_bad=0,a_guard=0,b_guard=0")
        if active:
            for letter in "ab":
                rows.append(f"SDOV,UPSTREAM,case={name},source={letter},rows=512,gate_nonzero=512,"
                            "up_nonzero=512,cutoff_negative=10,gated_nonzero=502,code_nonzero=250,"
                            "scale_nonzero=16,cutoff_with_up=10")
        if order or active:
            for j, src in enumerate(indices):
                win = bytes(28*src+b+int(b >= 16) for b in range(28)).hex()
                label = f"LOOK_WIN,case={name}" if active else f"ORDER_WIN,case={name},ordinal={j}"
                rows.append(f"SDOV,{label},source={'ab'[src]},winners={win},repeat_bad=0")
        rows.append(f"SDOV,CASE_END,{key},end={t & sd.MASK},issue={9 if single else 6},observe={2*polls},total={t-origin},"
                    f"polls={polls},sd_bad=0,pi_bad=0,disarmed=1,overflow=0,errors=0,rsp_bad=0")
        if watch:
            on = 1 if release or bridge else (case_no & 1) ^ (case_no >> 2)
            events.append((t-origin+75, 4, 0x6202))
            prev, triples = 0, []
            for ts, kind, value in events:
                tick = round((ts+80)*64/30)
                while tick-prev > 8191:
                    triples.append("0:8191:0")
                    prev += 8191
                triples.append(f"{kind}:{tick-prev}:{value}")
                prev = tick
            reg = 0x8800 + 2*len(triples) if on else 0
            rows += [f"SDOV,WATCH,case={name},on={on},vi_in=178,vi_out=190,start={origin},"
                     f"reg={reg:#06x},stable={on},clear=1,fast_raw=0x5b060002,fast_ok=1,min_words=2,sampled=1",
                     f"MARK,{name},tag=0x6201,lo={origin-80},hi={origin-70}",
                     f"MARK,{name},tag=0x6202,lo={step(70)},hi={step(10)}"]
            if on:
                rows.append(f"TRC,{name},events={len(triples)},lost=0,full=0,control=0x09")
                rows.extend("TE " + " ".join(triples[j:j+10]) for j in range(0, len(triples), 10))
    terminal = (duo.END if release or probes or partition else sd.END if watch and not bridge
                else sd.JOIN_END if sliced else duo.END)
    if length or phase_cuts:
        terminal = sd.END
    if distinct:
        terminal = sd.JOIN_END
    if balance:
        terminal = duo.BALANCE_END
    if resident:
        terminal = sd.END if watch else sd.JOIN_END
    if handoff:
        terminal = h.DEPTH_END if depth_sweep else h.WATCH_END if watch else h.RANK_END if rank else h.TERMINAL
    return ("\n".join(rows+[terminal])+"\n").encode()


class GenericRomLimit(unittest.TestCase):
    """A generic image may reach the USB buffer. Registered images keep ROM_LIMIT."""

    class Sent(Exception):
        pass

    def upload(self, fixture, size):
        link = mock.Mock(timeout=1)
        link._write_all.side_effect = self.Sent
        wire = runner.Wire(link, io.BytesIO(), fixture)
        wire.exchange(b"M", 0, size, image=bytes(size))

    def test_upload_boundary(self):
        for fixture, limit in (("generic-plain", 0x03800000), ("idle", runner.ROM_LIMIT), (None, runner.ROM_LIMIT)):
            with self.subTest(fixture=fixture):
                with self.assertRaises(self.Sent):
                    self.upload(fixture, limit)
                with self.assertRaisesRegex(ValueError, "invalid ROM window"):
                    self.upload(fixture, limit + 1)

    def test_load_boundary_and_digest(self):
        with tempfile.TemporaryDirectory(dir=fixture_parent()) as folder:
            path = Path(folder) / "image.z64"
            for fixture, limit in (("generic-plain", 0x03800000), ("idle", runner.ROM_LIMIT)):
                for size in (limit, limit + 1):
                    with path.open("wb") as file:
                        file.truncate(size)
                    with self.subTest(fixture=fixture, size=size), \
                            mock.patch.dict(runner.IMAGES, {fixture: (size, "a" * 64)}), \
                            mock.patch.object(runner, "digest", return_value="a" * 64) as digest:
                        if size > limit:
                            with self.assertRaisesRegex(ValueError, "wrong ROM length"):
                                runner.load_image(fixture, path)
                        else:
                            self.assertEqual(len(runner.load_image(fixture, path)), size)
                            digest.return_value = "b" * 64
                            with self.assertRaisesRegex(ValueError, "wrong ROM bytes"):
                                runner.load_image(fixture, path)

    def test_command_line_boundary(self):
        with tempfile.TemporaryDirectory(dir=fixture_parent()) as folder:
            path = Path(folder) / "image.z64"
            for size in (0x03800000, 0x03800001):
                with path.open("wb") as file:
                    file.truncate(size)
                error = io.StringIO()
                with self.subTest(size=size), mock.patch.dict(runner.IMAGES), \
                        mock.patch.object(runner.logs, "GENERIC_PREFIX", None), \
                        contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
                    # The too-long deadline stops a size that is accepted.
                    runner.main(["capture", "generic-plain", "--rom", str(path), "--zhash", "a" * 64,
                                 "--end-prefix", "END", "--serial", "none", "--out", folder + "/out", "--timeout", "3601"])
                self.assertIn("outside supported window" if size > 0x03800000 else "deadline above",
                              error.getvalue())


class Transport(unittest.TestCase):
    def test_ring_ready_fragmented_and_start_during_echo(self):
        wire = runner.Wire(None, io.BytesIO())
        chunks = iter((b"TBRE,REA", b"DY,aux=54425257\n"))
        def frame(_deadline):
            wire.text.extend(next(chunks))
        def exchange(code, arg):
            self.assertEqual((code, arg), (b"X", 0x54425257))
            wire.text.extend(b"TBRE,START,aux=54425257\nTBRE,END,ok\n")
        with patch.object(wire, "frame", side_effect=frame), patch.object(wire, "exchange", side_effect=exchange) as send, patch.object(runner.logs, "terminals", return_value=("TBRE,END,ok",)), patch.object(runner.logs, "verify", return_value={"ok": True}):
            self.assertEqual(wire.result("tinybrain-joint-ring-serial", 100), {"ok": True})
            send.assert_called_once()

    def test_ring_wrong_tag_and_duplicate_ready(self):
        wire = runner.Wire(None, io.BytesIO())
        wire.text.extend(b"TBRW,READY,aux=54425257\nTBRE,READY,aux=54425257\nTBRE,READY,aux=54425257\n")
        with patch.object(wire, "exchange") as send, patch.object(runner.logs, "terminals", return_value=()):
            with self.assertRaisesRegex(ValueError, "duplicate ring READY"):
                wire.result("tinybrain-joint-ring-serial", 100)
            send.assert_called_once_with(b"X", 0x54425257)

    def test_ring_aux_timeout_is_not_retried(self):
        wire = runner.Wire(None, io.BytesIO())
        wire.text.extend(b"TBRW,READY,aux=54425257\n")
        with patch.object(wire, "exchange", side_effect=TimeoutError) as send, patch.object(runner.logs, "terminals", return_value=()):
            with self.assertRaises(TimeoutError):
                wire.result("tinybrain-joint-ring-rolling", 100)
            send.assert_called_once()

    def test_ring_start_can_arrive_between_aux_reply_and_echo(self):
        start = b"TBRE,START,aux=54425257\n"
        frames = iter(((b"CMP", b"X", b""),
                       (b"PKT", b"U", b"\x01" + len(start).to_bytes(3, "big") + start),
                       (b"PKT", b"X", struct.pack(">I", 0x54425257))))
        link = SimpleNamespace(timeout=1, _write_all=lambda _data: None,
                               _frame=lambda _deadline: next(frames))
        wire = runner.Wire(link, io.BytesIO())
        wire.listening = True
        self.assertEqual(wire.exchange(b"X", 0x54425257), b"")
        self.assertIn(start, wire.text)

    def test_staged_three_preserves_observed_terminal(self):
        fixture = "tinybrain-staged-three"
        for steps, stop in ((0, 1), (1, 1), (2, 1), (3, 1), (3, 0)):
            with self.subTest(steps=steps, stop=stop):
                terminal = f"TBM3,END,prompt=23,steps={steps},stop={stop},bad=0,drain=1,release=1"
                wire = runner.Wire(None, io.BytesIO())
                wire.text.extend((terminal + "\n").encode())
                with patch.object(runner.logs, "verify", return_value={"terminal": terminal}) as verify:
                    self.assertEqual(runner.capture_terminal(fixture, wire.result(fixture, 100)), terminal)
                    verify.assert_called_once_with(fixture, wire.text)

    def test_staged_three_rejects_invalid_cap_and_failure(self):
        fixture = "tinybrain-staged-three"
        for terminal in (b"TBM3,END,prompt=23,steps=2,stop=0,bad=0,drain=1,release=1", b"TBM3,FAIL,bad=1"):
            with self.subTest(terminal=terminal):
                wire = runner.Wire(None, io.BytesIO())
                wire.text.extend(terminal + b"\n")
                with patch.object(runner.logs, "verify") as verify:
                    with self.assertRaisesRegex(ValueError, "wrong or unsuccessful guest terminal"):
                        wire.result(fixture, 100)
                    verify.assert_not_called()

    def test_pi_tight_uses_exclusive_page_admission(self):
        self.assertEqual(runner.IMAGES["tinybrain-pi-tight"],
                         (262144, "f36f7dcd2b17f6829513829252bb68d4b3e6d3b553f6c156b0ab63f413ae50ca"))
        wire = unittest.mock.Mock()
        wire.exchange.side_effect = lambda _cmd, key: {0: b"\0\0\0\0", 3: b"\0\0\0\0", 4: b"\0\0\0\0"}[key]
        self.assertEqual(runner.overlap_admission(wire), {0: 0, 3: 0, 4: 0})
        wire.exchange.side_effect = lambda _cmd, key: (1 if key == 4 else 0).to_bytes(4, "big")
        with self.assertRaises(ValueError):
            runner.overlap_admission(wire)

    def test_affine_usb_waits_for_idle_after_end(self):
        wire = runner.Wire(None, io.BytesIO())
        wire.text.extend(b"TBAQ,END,cases=24,bad=0\n")
        def receive_idle(_deadline):
            wire.text.extend(b"TBAQ,IDLE,sp=0x00000003,idle=1,bad=0\n")
        with patch.object(wire, "frame", side_effect=receive_idle) as frame, \
                patch.object(runner.logs, "verify", return_value={"ok": True}) as verify:
            self.assertEqual(wire.result("tinybrain-affine-usb", 100), {"ok": True})
            frame.assert_called_once()
            self.assertIn(b"TBAQ,IDLE,", verify.call_args.args[1])

    def test_long_range_trace_budget_only_credits_live_progress(self):
        wire = runner.Wire(None, io.BytesIO(), "sd-range")
        wire.listening = True
        self.assertGreater(wire.text_limit, runner.TEXT_LIMIT)
        self.assertEqual(runner.Wire(None,io.BytesIO()).text_limit,runner.TEXT_LIMIT)
        wire.debug(debug(b"x" * runner.WIRE_BYTES_PER_SECOND)[2])
        with patch.object(runner.time, "monotonic", return_value=1), patch.object(
                wire, "frame", side_effect=TimeoutError) as frame:
            with self.assertRaises(TimeoutError):
                wire.result("sd-range", 100)
            frame.assert_called_once_with(101)
            with self.assertRaises(TimeoutError):
                wire.result("sd-range", 500)
            frame.assert_called_with(301)
        wire.text_limit = len(wire.text)
        with self.assertRaisesRegex(ValueError, "USB text volume"):
            wire.debug(debug(b"x")[2])

    def test_pinned_capture_and_restore_read_the_same_git_tree(self):
        with patch.dict(os.environ, {"T64_Q8_REVISION": "abc123"}, clear=True), \
                patch.object(run_q8_mac.subprocess, "check_output") as read, \
                patch.object(run_q8_mac.subprocess, "run") as run, \
                patch.object(Path, "read_bytes", side_effect=AssertionError("read working tree")):
            read.side_effect = lambda cmd, **kw: "abc123\n" if cmd[1] == "rev-parse" else b"pass"
            for action in ("capture", "restore", "replay"):
                run_q8_mac.main([action, "example"])
                self.assertIn(b"source_revision='abc123'", run.call_args.kwargs["input"])
            expected = ["abc123:" + rel for rel in run_q8_mac.SOURCES.values()]
            self.assertEqual([call.args[0][2] for call in read.call_args_list
                              if call.args[0][1] == "show"], expected * 3)

    def test_reservation_follows_all_transitions_without_claiming_a_lock(self):
        with patch.dict(os.environ, {"T64_SC64_RESERVATION_NAME": "q8-test",
                                     "T64_SC64_LOCK_HELD": "1"}, clear=True):
            for action in ("capture", "restore", "replay"):
                argv = shlex.split(run_q8_mac.remote_command([action, "a b"]))
                self.assertIn("T64_SC64_RESERVATION_NAME=q8-test", argv)
                self.assertNotIn("T64_SC64_LOCK_HELD=1", argv)
                self.assertEqual(argv[-2:], [action, "a b"])
        with patch.dict(os.environ, {}, clear=True):
            self.assertNotIn("RESERVATION_NAME", run_q8_mac.remote_command(["capture"]))


def fixture_parent():
    """One short synthetic capture per directory. Leave 25 GiB free on Optane."""
    optane = Path("/Volumes/Optane")
    scratch = optane / "scratch/tensor64-console"
    work = Path("/Volumes/sNVM/agent-work")
    try:
        # Even a large simulated receipt is much smaller than this 1 GiB margin.
        if optane.is_mount() and scratch.is_dir() and shutil.disk_usage(scratch).free >= 26 << 30:
            return scratch
    except OSError:
        pass
    return work if work.is_dir() else Path.cwd()


class Capture(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="q8-capture-test-", dir=fixture_parent())
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.images = {"idle": b"synthetic idle", "reduce": b"T64STATUS1T64WORK1reduce",
                       "v6-value-decode": b"T64STATUS1T64WORK1v6-value-decode",
                       "sd": b"T64STATUS1T64WORK1sd",
                       "phase": b"T64STATUS1T64WORK1phase",
                       "cadence": b"T64STATUS1T64WORK1cadence",
                       "break": b"T64STATUS1T64WORK1break",
                       "mixed": b"T64STATUS1T64WORK1mixed",
                       "consumer": b"T64STATUS1T64WORK1consumer",
                       "volume": b"T64STATUS1T64WORK1volume",
                       "join": b"T64STATUS1T64WORK1join",
                       "engine": b"T64STATUS1T64WORK1engine",
                       "stream": b"T64STATUS1T64WORK1stream",
                       "extent": b"T64STATUS1T64WORK1extent",
                       "window": b"T64STATUS1T64WORK1window",
                       "sd-rsp": b"T64STATUS1T64WORK1sd-rsp",
                       "sd-look": b"T64STATUS1T64WORK1sd-look",
                       "sd-watch": b"T64STATUS1T64WORK1sd-watch",
                       "sd-scan": b"T64STATUS1T64WORK1sd-scan",
                       "sd-retire": b"T64STATUS1T64WORK1sd-retire",
                       "sd-cache": b"T64STATUS1T64WORK1sd-cache",
                       "sd-duo": b"T64STATUS1T64WORK1sd-duo",
                       "sd-slice": b"T64STATUS1T64WORK1sd-slice",
                       "sd-gated": b"T64STATUS1T64WORK1sd-gated",
                       "sd-gated-watch": b"T64STATUS1T64WORK1sd-gated-watch",
                       "sd-place": b"T64STATUS1T64WORK1sd-place",
                       "sd-cross": b"T64STATUS1T64WORK1sd-cross",
                       "sd-factor": b"T64STATUS1T64WORK1sd-factor",
                       "sd-order": b"T64STATUS1T64WORK1sd-order",
                       "sd-gated-look": b"T64STATUS1T64WORK1sd-gated-look",
                       "sd-gated-look-watch": b"T64STATUS1T64WORK1sd-gated-look-watch",
                       "sd-tail-release": b"T64STATUS1T64WORK1sd-tail-release",
                       "sd-bridge": b"T64STATUS1T64WORK1sd-bridge",
                       "sd-mid": b"T64STATUS1T64WORK1sd-mid",
                       "sd-chain": b"T64STATUS1T64WORK1sd-chain",
                       "sd-chain-watch": b"T64STATUS1T64WORK1sd-chain-watch",
                       "sd-chain-slots": b"T64STATUS1T64WORK1sd-chain-slots",
                       "sd-chain-length": b"T64STATUS1T64WORK1sd-chain-length",
                       "sd-chain-tile": b"T64STATUS1T64WORK1sd-chain-tile",
                       "sd-chain-tile-watch": b"T64STATUS1T64WORK1sd-chain-tile-watch",
                       "sd-chain-probe": b"T64STATUS1T64WORK1sd-chain-probe",
                       "sd-chain-hot": b"T64STATUS1T64WORK1sd-chain-hot",
                       "sd-chain-partition": b"T64STATUS1T64WORK1sd-chain-partition",
                       "sd-chain-phase": b"T64STATUS1T64WORK1sd-chain-phase",
                       "sd-chain-distinct": b"T64STATUS1T64WORK1sd-chain-distinct",
                       "sd-chain-balance": b"T64STATUS1T64WORK1sd-chain-balance",
                       "sd-chain-resident": b"T64STATUS1T64WORK1sd-chain-resident",
                       "sd-chain-prefix": b"T64STATUS1T64WORK1sd-chain-prefix",
                       "sd-handoff": b"T64STATUS1T64WORK1sd-handoff",
                       "sd-rank": b"T64STATUS1T64WORK1sd-rank",
                       "sd-rank-watch": b"T64STATUS1T64WORK1sd-rank-watch",
                       "sd-depth": b"T64STATUS1T64WORK1sd-depth",
                       "sd-long": b"T64STATUS1T64WORK1sd-long",
                       "sd-choice": b"T64STATUS1T64WORK1sd-choice",
                       "sd-range": b"T64STATUS1T64WORK1sd-range",
                       "sd-table": b"T64STATUS1T64WORK1sd-table",
                       "sd-chain-resident-watch": b"T64STATUS1T64WORK1sd-chain-resident-watch",
                       "sd-chain-all-hot": b"T64STATUS1T64WORK1sd-chain-all-hot",
                       "sd-restart": b"T64STATUS1T64WORK1sd-restart",
                       "sd-phase": b"T64STATUS1T64WORK1sd-phase",
                       "sd-phase-cross": b"T64STATUS1T64WORK1sd-phase-cross",
                       "sd-phase-split": b"T64STATUS1T64WORK1sd-phase-split",
                       "sd-phase-holdout": b"T64STATUS1T64WORK1sd-phase-holdout",
                       "sd-live": b"T64STATUS1T64WORK1sd-live",
                       "sd-resident": b"T64STATUS1T64WORK1sd-resident",
                       "pipe": b"T64STATUS1T64WORK1pipe",
                       "tuned": b"T64STATUS1T64WORK1tuned",
                       "dense": b"T64STATUS1T64WORK1dense",
                       "checkpoint": b"T64STATUS1T64WORK1checkpoint",
                       "checkpoint-text": b"T64STATUS1T64WORK1checkpoint-text",
                       "period": b"T64STATUS1T64WORK1period",
                       "period-tile": b"T64STATUS1T64WORK1period-tile",
                       "period-tile-clear": b"T64STATUS1T64WORK1period-tile-clear",
                       "period-tile-lean": b"T64STATUS1T64WORK1period-tile-lean",
                       "period-resident": b"T64STATUS1T64WORK1period-resident",
                       "full-head": b"T64STATUS1T64WORK1full-head",
                       "full-resident": b"T64STATUS1T64WORK1full-resident",
                       "full-packet": b"T64STATUS1T64WORK1full-packet",
                       "packet-retry": b"T64STATUS1T64WORK1packet-retry",
                       "packet-layout": b"T64STATUS1T64WORK1packet-layout",
                       "packet-path": b"T64STATUS1T64WORK1packet-path",
                       "packet-scope": b"T64STATUS1T64WORK1packet-scope",
                       "packet-fixed": b"T64STATUS1T64WORK1packet-fixed",
                       "pi-projection": b"T64STATUS1T64WORK1pi-projection",
                  "pi-scatter": b"T64STATUS1T64WORK1pi-scatter",
                       "head-sd": b"T64STATUS1T64WORK1head-sd",
                       "head-banks": b"T64STATUS1T64WORK1head-banks",
                       "pi-window": b"T64STATUS1T64WORK1pi-window",
                       "pi-vi": b"T64STATUS1T64WORK1pi-vi",
                       "pi-origin": b"T64STATUS1T64WORK1pi-origin",
                       "pi-far": b"T64STATUS1T64WORK1pi-far",
                       "pi-feedback": b"T64STATUS1T64WORK1pi-feedback",
                       "pi-priced": b"T64STATUS1T64WORK1pi-priced",
                       "pace": b"T64STATUS1T64WORK1pace",
                       "anchor": b"T64STATUS1T64WORK1anchor",
                       "dither": b"T64STATUS1T64WORK1dither",
                       "holdout": b"T64STATUS1T64WORK1holdout",
                       "select": b"T64STATUS1T64WORK1select", "pi": b"T64STATUS1T64WORK1pi"}
        # Synthetic fixtures use a transparent byte encoding in place of the
        # external digest command. No hardware code or lock is imported.
        images = {key: (len(data), data.hex()) for key, data in self.images.items()}
        for change in (patch.object(runner, "IMAGES", images),
                       patch.object(runner, "digest", bytes.hex)):
            change.start()
            self.addCleanup(change.stop)

    def invoke(self, name="reduce", *, output=None, start="idle", fault=None,
               after=None, rejected=None, resume=None, silent=None, silent_idle=None,
               verify_timeout=None, handoff_layout=None, rejected_guest=None, serial="SC64TEST",
               label=None, reuse_layout_data=None, reuse_mailbox_data=None, fill=None):
        self.out = self.root / ("case-" + (label or name))
        # Materialize only this test's target. Keep any deliberately corrupted
        # bytes a negative test supplied and the previously staged image intact.
        rom = self.root / name
        if not rom.exists():
            rom.write_bytes(self.images[name])
        self.link = FakeLink(self.images[start], reducer() if output is None else output, fault)
        args = SimpleNamespace(fixture=name, action="restore" if name == "idle" else "capture",
                               serial=serial, rom=rom, timeout=2, after=after,
                               out=self.out, after_rejected_split=rejected, resume_staged=resume,
                               resume_silent_mixed=silent, after_silent_checkpoint=silent_idle,
                               after_verify_timeout=verify_timeout, after_handoff_layout=handoff_layout,
                               after_rejected_guest=rejected_guest, reuse_layout_data=reuse_layout_data,
                               reuse_mailbox_data=reuse_mailbox_data, fill=fill)
        return runner.run(args, session=self.link.session, serial=self.link.serial,
                          revision="synthetic")

    def test_missing_decoder_precedes_hardware(self):
        with patch.object(runner.logs, "terminals", side_effect=KeyError("reduce")), \
                patch.object(FakeLink, "session") as session:
            with self.assertRaisesRegex(ValueError, "missing terminal registration"):
                self.invoke()
            session.assert_not_called()

    def test_q6d_event_preflight_resolves_both_wire_profiles(self):
        for fixture in (runner.logs.JOINT_WHOLE_V6_Q6D_EVENTS_FIXTURE,
                        runner.logs.JOINT_WHOLE_V6_Q6D_CONTROL_EVENTS_FIXTURE):
            with self.subTest(fixture=fixture):
                self.images[fixture] = b"offline Q6D event preflight"
                args = SimpleNamespace(fixture=fixture, action="capture", serial="SC64TEST",
                                        after=None, after_rejected_split=None, resume_staged=None,
                                        resume_silent_mixed=None, rom=self.root / fixture)
                with patch.object(runner, "overlap_operator"), \
                        patch.object(runner, "load_image", side_effect=RuntimeError("offline boundary")) as image:
                    with self.assertRaisesRegex(RuntimeError, "offline boundary"):
                        runner.run(args, session=None, serial=None, revision="synthetic", physical=True)
                image.assert_called_once_with(fixture, args.rom)
                self.assertIn("TBDS,END,prompt=23,steps=3,stop=1,bad=0,drain=1,release=1",
                              runner.logs.terminals(fixture))
                self.assertEqual(runner.logs.JOINT_FRESH_AUX_TAGS[fixture], "TBDS")

    def test_materialize_only_requested_rom(self):
        self.assertEqual(list(self.root.iterdir()), [])
        self.invoke()
        self.assertEqual([p.name for p in self.root.iterdir() if p.is_file()], ["reduce"])
        with patch("shutil.disk_usage", return_value=SimpleNamespace(free=25 << 30)):
            self.assertNotIn("/Volumes/Optane/", str(fixture_parent()))

    def test_rejected_v6z_is_idle_only(self):
        raw = b"V6Z,END,mode=image_c,cases=12,errors=4,restored=1\n"
        with self.assertRaisesRegex(ValueError, "wrong or unsuccessful guest terminal"):
            self.invoke("v6-value-decode", output=raw)
        failed = self.out/"capture.json"
        with self.assertRaisesRegex(ValueError, "unexpected guest failure log"):
            self.invoke("idle", start="v6-value-decode", rejected_guest=failed, label="unreviewed")
        self.assertFalse(self.link.synced)
        with patch.object(runner, "V6Z_FAILED_LOG", raw.hex()):
            data = self.invoke("idle", start="v6-value-decode", rejected_guest=failed, output=IDLE)
        self.assertEqual(data["sram_after"], data["expected_sram"])
        self.assertEqual(json.loads(failed.read_text())["status"], "failed")

    def test_range_overflow_restores_without_accepting_timing(self):
        raw = b"SDOV,END,mode=image_c,cases=2,errors=1\n"
        with self.assertRaisesRegex(ValueError, "wrong or unsuccessful guest terminal"):
            self.invoke("sd-range", output=raw)
        failed = self.out/"capture.json"
        with self.assertRaisesRegex(ValueError, "unexpected guest failure log"):
            self.invoke("idle", start="sd-range", rejected_guest=failed, label="unreviewed")
        self.assertFalse(self.link.synced)
        with patch.object(runner, "RANGE_FAILED_LOG", raw.hex()):
            data = self.invoke("idle", start="sd-range", rejected_guest=failed, output=IDLE)
        self.assertEqual(data["sram_after"], data["expected_sram"])
        self.assertEqual(json.loads(failed.read_text())["status"], "failed")

    def test_rejected_scatter_returns_only_exact_failure_to_idle(self):
        raw = (b"PROJ,END,mode=image_c,cases=1,errors=1\nQ8PIPE,END,pass=0,errors=1\n"
               b"Q8,END,pass=0,errors=1\n")
        with self.assertRaisesRegex(ValueError, "wrong or unsuccessful guest terminal"):
            self.invoke("pi-scatter", output=raw)
        failed = self.out/"capture.json"
        prior = failed.read_text()
        with self.assertRaisesRegex(ValueError, "unexpected guest failure log"):
            self.invoke("idle", start="pi-scatter", rejected_guest=failed, label="unreviewed")
        self.assertFalse(self.link.synced)
        with patch.object(runner, "SCATTER_FAILED_LOG", raw.hex()):
            with self.assertRaisesRegex(ValueError, "resident ROM"):
                self.invoke("idle", start="pi-scatter", rejected_guest=failed, fault="resident", label="changed")
            self.assertFalse(self.link.aux)
            data = self.invoke("idle", start="pi-scatter", rejected_guest=failed, output=IDLE)
        self.assertEqual(data["sram_after"], data["expected_sram"])
        self.assertEqual(failed.read_text(), prior)

    def test_rejected_layout_rechecks_log_and_live_state_before_idle(self):
        raw = duo_fixture(handoff=True)
        with patch.object(runner.logs, "verify", side_effect=ValueError("expected SDOV CHAIN_LAYOUT")):
            with self.assertRaisesRegex(ValueError, "CHAIN_LAYOUT"):
                self.invoke("sd-handoff", output=raw)
        failed = self.out/"capture.json"
        prior = failed.read_text()
        with self.assertRaisesRegex(ValueError, "resident ROM"):
            self.invoke("idle", start="sd-handoff", handoff_layout=failed, fault="resident", label="changed")
        self.assertFalse(self.link.aux)
        data = self.invoke("idle", start="sd-handoff", handoff_layout=failed, output=IDLE)
        self.assertEqual(data["sram_after"], json.loads(prior)["sram_before"])
        self.assertEqual(data["state"], "idle")
        self.assertEqual(failed.read_text(), prior)
        failed.with_name("usb.log").write_bytes(b"incomplete\n")
        with self.assertRaises(ValueError):
            self.invoke("idle", start="sd-handoff", handoff_layout=failed, label="truncated")
        self.assertFalse(self.link.synced)

    def test_post_terminal_digest_timeout_allows_verified_idle_only(self):
        def digest(data):
            if self.link.staged and len(data) == runner.SAVE_REGION[1]:
                raise runner.subprocess.TimeoutExpired(["zhash", "-"], 15)
            return data.hex()

        with patch.object(runner, "digest", digest), self.assertRaises(runner.subprocess.TimeoutExpired):
            self.invoke()
        failed = self.out / "capture.json"
        original = failed.read_text()
        self.assertEqual(json.loads(original)["phase"], "verify_state")
        with self.assertRaisesRegex(ValueError, "digest timeout"):
            self.invoke("reduce", verify_timeout=failed)
        self.assertFalse(self.link.synced)
        with self.assertRaisesRegex(ValueError, "resident ROM"):
            self.invoke("idle", start="reduce", verify_timeout=failed, fault="resident", label="changed")
        self.assertFalse(self.link.aux)
        data = self.invoke("idle", start="reduce", verify_timeout=failed, output=IDLE)
        self.assertEqual(data["state"], "idle")
        self.assertEqual(data["replayed_terminal"], runner.logs.terminals("reduce")[0])
        self.assertEqual(data["sram_after"], json.loads(original)["sram_before"])
        self.assertEqual(failed.read_text(), original)
        failed.with_name("usb.log").write_bytes(b"incomplete\n")
        with self.assertRaises(ValueError):
            self.invoke("idle", start="reduce", verify_timeout=failed, label="incomplete")
        self.assertFalse(self.link.synced)

    def test_checkpoint_second_timeout_returns_to_idle(self):
        with self.assertRaises(TimeoutError):
            self.invoke("checkpoint", fault="header_only")
        original = self.out / "capture.json"
        with self.assertRaises(ValueError):
            self.invoke("idle", start="checkpoint", silent_idle=original, output=IDLE, label="first_only")
        with self.assertRaises(TimeoutError):
            self.invoke("checkpoint", start="checkpoint", silent=original, label="second", fault="header_only")
        second = self.out / "capture.json"
        with self.assertRaises(ValueError):
            self.invoke("idle", start="checkpoint", silent_idle=second, fault="resident", label="changed")
        self.assertFalse(self.link.aux)
        result = self.invoke("idle", start="checkpoint", silent_idle=second, output=IDLE)
        self.assertEqual(self.link.aux, [runner.PING, runner.HALT, runner.REBOOT])
        self.assertEqual(result["state"], "idle")
        self.assertEqual(result["failed_checkpoint_receipt"], str(second))

    def test_checkpoint_silent_boot(self):
        with self.assertRaises(TimeoutError):
            self.invoke("checkpoint", fault="header_only")
        failed = self.out / "capture.json"
        with self.assertRaises(ValueError):
            self.invoke("checkpoint", start="checkpoint", silent=failed, label="different", fault="resident")
        self.assertFalse(self.link.aux)
        result = self.invoke("checkpoint", start="checkpoint", silent=failed, label="resumed",
                             output=dense_fixture(checkpoint=True))
        self.assertEqual(result["silent_boot_receipt"], str(failed))
        self.assertEqual(self.link.aux, [runner.PING, runner.REBOOT])
        self.assertFalse(self.link.staged)
        with self.assertRaises(TimeoutError):
            self.invoke("checkpoint", fault="silent", label="unrecognized")
        with self.assertRaises(ValueError):
            self.invoke("checkpoint", start="checkpoint", silent=self.out / "capture.json", label="refused")
        self.assertFalse(self.link.synced)

    def test_empty_mixed_boot_requires_live_match_and_ping(self):
        with self.assertRaises(TimeoutError):
            self.invoke("mixed", fault="silent")
        failed = self.out / "capture.json"
        original = failed.read_text()
        with self.assertRaises(ValueError):
            self.invoke("mixed", start="mixed", silent=failed, fault="resident", label="changed")
        self.assertFalse(self.link.aux)
        with self.assertRaises(TimeoutError):
            self.invoke("mixed", start="mixed", silent=failed, fault="no_ping", label="unresponsive")
        self.assertEqual(self.link.aux, [runner.PING])
        data = self.invoke("mixed", start="mixed", silent=failed, output=phase_fixture(mixed=True),
                           label="observed")
        self.assertEqual(self.link.aux, [runner.PING, runner.REBOOT])
        self.assertNotIn(b"M", [w[0] for w in self.link.writes])
        self.assertEqual(data["silent_boot_receipt"], str(failed))
        self.assertEqual(failed.read_text(), original)
        failed.with_name("usb.log").write_bytes(b"partial text")
        with self.assertRaisesRegex(ValueError, "silent mixed boot"):
            self.invoke("mixed", start="mixed", silent=failed, label="partial")
        self.assertFalse(self.link.synced)

    def test_reuse_marks_are_cleared_before_staging(self):
        offset, size = runner.FILL_LIMIT - 128, 64
        layout = json.dumps(dict(mark_address=runner.PI_ROM_BASE + offset, mark_bytes=size))
        receipt = self.invoke(reuse_layout_data=layout)
        self.assertEqual(receipt["reuse_marks"], dict(offset=offset, bytes=size, zero_verified=True))
        writes = self.link.writes
        halt = writes.index((b"X", runner.HALT, 0))
        self.assertEqual(writes[halt + 1:halt + 4],
                         [(b"M", offset, size), (b"m", offset, size),
                          (b"M", 0, len(self.images["reduce"]))])
        with self.assertRaisesRegex(ValueError, "reuse mark invalidation readback"):
            self.invoke(reuse_layout_data=layout, fault="reuse_readback", label="bad-marks")
        self.assertFalse(self.link.staged)
        self.assertEqual(self.link.aux, [runner.PING, runner.HALT])

    def test_usb_only_fill_writes_and_verifies_before_warm_boot(self):
        offset = runner.ROM_LIMIT + 128
        plan = self.root / "guards.json"
        plan.write_text(json.dumps({"writes": [[runner.PI_ROM_BASE + offset, "deadcafe"]]}))
        data = self.invoke(fill=plan)
        writes = self.link.writes
        guard = writes.index((b"M", offset, 4))
        self.assertEqual(writes[guard + 1:guard + 3], [(b"m", offset, 4), (b"X", runner.REBOOT, 0)])
        self.assertEqual(data["fill"]["writes_verified"], 1)
        self.assertEqual(data["fill"]["sectors"], 0)
        self.assertFalse({b"i", b"s"} & {command for command, _, _ in writes})

    def test_same_rom_reuse_writes_only_the_verified_mailbox(self):
        first = self.invoke()
        receipt = self.out / "capture.json"
        mark, mailbox = runner.FILL_LIMIT - 128, runner.FILL_LIMIT - 512
        layout = json.dumps(dict(
            mark_address=runner.PI_ROM_BASE + mark, mark_bytes=64,
            mailbox_address=runner.PI_ROM_BASE + mailbox, mailbox_bytes=160,
            runtime_rom_bytes=first["rom_bytes"], runtime_rom_zhash=first["rom_zhash"],
        ))
        packet = struct.pack(">40I", 0x54363450, 11, 1, 21, 9, *([0] * 35))
        result = self.invoke(start="reduce", after=receipt, reuse_layout_data=layout,
                             reuse_mailbox_data=packet.hex(), label="reuse")
        self.assertEqual(self.link.aux, [runner.PING, runner.HALT, runner.REBOOT])
        self.assertEqual(self.link.volatile, {mailbox: packet})
        self.assertEqual([w for w in self.link.writes if w[0] == b"M"], [(b"M", mailbox, 160)])
        self.assertTrue(result["reuse_marks"]["preserved"])
        self.assertTrue(result["reuse_mailbox"]["readback_verified"])
        registered = dict(json.loads(layout), runtime_rom_zhash="0" * 64,
                          runtime_roms=[[first["rom_bytes"], first["rom_zhash"]]])
        result = self.invoke(start="reduce", after=receipt, reuse_layout_data=json.dumps(registered),
                             reuse_mailbox_data=packet.hex(), label="registered-reuse")
        self.assertEqual(self.link.volatile, {mailbox: packet})
        self.assertTrue(result["reuse_mailbox"]["readback_verified"])
        registered["runtime_roms"][0][0] += 1
        with self.assertRaisesRegex(ValueError, "registered runtime ROM"):
            self.invoke(start="reduce", after=receipt, reuse_layout_data=json.dumps(registered),
                        reuse_mailbox_data=packet.hex(), label="unregistered-reuse")
        self.assertFalse(self.link.staged)
        with self.assertRaisesRegex(ValueError, "invalid Runtime2 mailbox packet"):
            self.invoke(start="reduce", after=receipt, reuse_layout_data=layout,
                        reuse_mailbox_data=bytes(160).hex(), label="invalid-reuse")
        self.assertFalse(self.link.synced)

    def test_matched_chain_requires_separate_calls(self):
        data = self.invoke()
        self.assertEqual(data["evidence"], "synthetic-capture")
        self.assertEqual(data["result"]["bands"]["live_pos_fp16"]["paired_mean_count"], 9)
        self.assertEqual(data["sram_before"], data["sram_after"])
        self.assertEqual(self.link.aux, [runner.PING, runner.HALT, runner.REBOOT])
        self.assertTrue(self.link.closed and self.link.released)
        self.assertEqual(self.link.rom, self.images["reduce"])
        self.assertEqual((self.out / "usb.log").read_bytes(), reducer())
        data = self.invoke("select", output=selector(), start="reduce",
                           after=self.out / "capture.json")
        self.assertEqual(data["result"]["ascending"]["delta_mean_count"], 20)
        data = self.invoke("idle", output=IDLE, start="select", after=self.out / "capture.json")
        self.assertEqual(data["state"], "idle")
        self.assertEqual(self.link.rom, self.images["idle"])

    def test_preflight_failures_do_not_stage(self):
        for fault in ("save_type", "resident", "identifier", "bad_echo", "no_echo"):
            with self.subTest(fault=fault):
                with self.assertRaises((ValueError, TimeoutError)):
                    self.invoke(fault=fault, label=fault)
                self.assertFalse(self.link.staged)
                self.assertNotIn(runner.REBOOT, self.link.aux)
                self.assertTrue(self.link.closed and self.link.released)

    def test_verified_resume_reads_chunks_without_second_halt_or_upload(self):
        with self.assertRaisesRegex(TimeoutError, "read at 0x0"):
            self.invoke("pi", fault="read_timeout")
        self.assertEqual(self.link.aux, [runner.PING, runner.HALT])
        prior = self.out / "capture.json"
        saved = prior.read_text()
        r = self.invoke("pi", start="pi", resume=prior, output=pi_fixture(), label="resume")
        self.assertEqual(self.link.aux, [runner.PING, runner.REBOOT])
        self.assertTrue(r["readback_verified"])
        self.assertEqual(r["state"], "pi")
        self.assertNotIn(b"M", [c for c, _, _ in self.link.writes])
        self.assertTrue(all(n + 8 < 510 for c, _, n in self.link.writes if c == b"m"))
        self.assertEqual([a for c, a, _ in self.link.writes
                          if c == b"m" and a >= runner.SAVE_REGION[0]],
                         list(range(0x03fe0000, 0x03fe8000, 496)) * 2)
        self.assertEqual(prior.read_text(), saved)
        for fault in ("resident", "save_type"):
            with self.assertRaises(ValueError):
                self.invoke("pi", start="pi", fault=fault, resume=prior, label=fault)
            self.assertFalse(self.link.aux)
            self.assertFalse(self.link.staged)
        with self.assertRaisesRegex(ValueError, "timeout"):
            self.invoke("select", resume=prior)
        self.assertFalse(self.link.synced)
        prior.with_name("usb.log").write_text("partial boot")
        with self.assertRaisesRegex(ValueError, "timeout"):
            self.invoke("pi", resume=prior)
        self.assertFalse(self.link.synced)

    def test_range_includes_short_last_chunk(self):
        link = FakeLink(bytes(range(23)), b"")
        link.resync()
        wire = runner.Wire(link, io.BytesIO())
        with patch.object(runner, "READ_CHUNK", 8):
            self.assertEqual(wire.read_range(2, 21), bytes(range(2, 23)))
        self.assertEqual(link.writes, [(b"m", 2, 8), (b"m", 10, 8), (b"m", 18, 5)])

    def test_reviewed_terminal_can_release_ownership_without_accepting_timing(self):
        with self.assertRaisesRegex(ValueError, "stage sum"):
            self.invoke(output=reducer().replace(b"band_total=12", b"band_total=14", 1))
        failed = self.out / "capture.json"
        original = failed.read_text()
        with self.assertRaisesRegex(ValueError, "receipt"):
            self.invoke("select", after=failed)
        continued = self.invoke("select", output=selector(), start="reduce", rejected=failed)
        self.assertEqual(continued["rejected_residuals"], [2] + [0] * 7)
        self.assertEqual(continued["sram_before"], json.loads(original)["sram_before"])
        self.assertEqual(continued["state"], "select")
        self.assertEqual(failed.read_text(), original)
        self.assertEqual(self.link.aux, [runner.PING, runner.HALT, runner.REBOOT])

    def test_reconciliation_checks_live_bytes_and_rejects_any_other_failure(self):
        with self.assertRaisesRegex(ValueError, "stage sum"):
            self.invoke(output=reducer().replace(b"band_total=12", b"band_total=11", 1))
        failed = self.out / "capture.json"
        original = json.loads(failed.read_text())
        for field, val, why in (("sram_before", "wrong", "SRAM changed"),
                                ("firmware", [2, 21, 0], "firmware changed"),
                                ("phase", "stage", "expected the reviewed"),
                                ("readback_verified", False, "expected the reviewed")):
            failed.write_text(json.dumps(dict(original, **{field: val})))
            with self.assertRaisesRegex(ValueError, why):
                self.invoke("idle", rejected=failed, start="reduce", label=field)
            self.assertEqual(self.link.aux, [])
        failed.write_text(json.dumps(original))
        with self.assertRaisesRegex(ValueError, "resident"):
            self.invoke("idle", rejected=failed, start="reduce", fault="resident")
        self.assertEqual(self.link.aux, [])
        for log in (reducer(), reducer()[:-19], reducer().replace(b"winner=83", b"winner=84"),
                    reducer() + b"T64BENCH,CRASH\n"):
            failed.with_name("usb.log").write_bytes(log)
            with self.assertRaises(ValueError):
                self.invoke("idle", rejected=failed, start="reduce")
            self.assertFalse(self.link.synced)

    def test_wrong_port_and_image(self):
        with self.assertRaises(ValueError):
            self.invoke(serial="SC64OTHER")
        self.assertFalse(self.link.synced)
        self.assertTrue(self.link.released)
        (self.root / "select").write_bytes(b"?" * len(self.images["select"]))
        with self.assertRaisesRegex(ValueError, "ROM bytes"):
            self.invoke("select")
        self.assertFalse(self.link.synced)

    def test_stage_faults_stop_without_boot_or_recovery(self):
        for fault, problem in (("readback", ValueError), ("transport", OSError),
                               ("interrupt", KeyboardInterrupt), ("watchdog", SystemExit)):
            with self.subTest(fault=fault):
                with self.assertRaises(problem):
                    self.invoke(fault=fault, label=fault)
                saved = json.loads((self.out / "capture.json").read_text())
                self.assertEqual((saved["status"], saved["state"]), ("failed", "unresolved"))
                self.assertEqual(self.link.aux, [runner.PING, runner.HALT])
                self.assertTrue(self.link.closed and self.link.released)
                with self.assertRaisesRegex(ValueError, "receipt"):
                    self.invoke("idle", after=self.out / "capture.json")
                self.assertFalse(self.link.synced)

    def test_failed_or_partial_capture_is_preserved(self):
        for key, text in (("eof", reducer()[:-22]),
                          ("check", reducer().replace(b"winner=83", b"winner=84")),
                          ("guest", b"T64BENCH,CRASH,kind=cpu\n"),
                          ("late_crash", reducer()), ("sram", reducer())):
            with self.subTest(reason=key):
                with self.assertRaises((ValueError, TimeoutError)):
                    self.invoke(output=text, label=key, fault=key)
                saved = json.loads((self.out / "capture.json").read_text())
                self.assertEqual(saved["status"], "failed")
                self.assertEqual(saved["state"], "unresolved")
                self.assertTrue((self.out / "usb.log").read_bytes().startswith(text))
                self.assertEqual(self.link.aux.count(runner.REBOOT), 1)
                self.assertTrue(self.link.released)

    def test_neither_screenshot_nor_bad_packet_can_pass(self):
        output = io.BytesIO()
        wire = runner.Wire(None, output)
        wire.debug(debug(reducer(), 4)[2])
        self.assertEqual(output.getvalue(), b"")
        with self.assertRaises(ValueError):
            wire.debug(b"\x01\x00\x00\x05bad")
        with self.assertRaises(ValueError):
            wire.debug(debug(b"stale\n")[2])

    def test_replay_rejects_wrong_guest_and_corruption(self):
        for trace in (selector().replace(b"pass=5", b"pass=4"), selector() + selector(),
                      selector().replace(b"3d4ccccd", b"3d4cccce"), reducer(),
                      selector().replace(b"total=120", b"total=0"), selector()[:-1]):
            with self.assertRaises(ValueError):
                runner.logs.verify("select", trace)
        result = runner.logs.verify("reduce", reducer().replace(b"\n", b"\r\n\0"))
        self.assertEqual(result["vector_prep"]["total"], 13)

    def test_pack_control_is_replay_only(self):
        text = ("\n".join(test_q8_band.TimingLog.capture()) + "\n").encode()
        self.assertNotIn("pack", runner.IMAGES)
        self.assertEqual(runner.logs.verify("pack", text)["runtime_pack"]["totals"], [17, 17])
        with self.assertRaisesRegex(ValueError, "four-arm"):
            runner.logs.verify("reduce", text)
        with self.assertRaisesRegex(ValueError, "packing"):
            runner.logs.verify("pack", reducer())

    def test_pipe_fill_drain_and_prep_once(self):
        data = self.invoke("pipe", output=pipe_fixture())["result"]
        self.assertEqual(data["serial"]["compute"], 560)
        self.assertEqual(data["overlap"]["drain"], 70)
        self.assertEqual(data["overlap"]["first_fill"], 106)
        self.assertEqual(data["saved"]["wait"], 7 * 70)
        self.assertEqual(data["overlap"]["with_prep"] - data["overlap"]["wall"], 30)
        self.assertEqual(data["saved"]["wall"], data["saved"]["with_prep"])
        self.assertEqual(len(data["cases"][1]["conditional"]["waits"]), 7)
        for mode in ("serial", "overlap"):
            m = data[mode]
            self.assertEqual(m["wall"], sum(m[k] for k in ("launch", "compute", "wait", "other")))
        self.invoke("idle", output=IDLE, start="pipe", after=self.out / "capture.json")

    def test_dense_packed_layout_and_guards(self):
        raw = dense_fixture()
        result = self.invoke("dense", output=raw)["result"]
        self.assertEqual(result["saved"]["extra_bytes"], 198656)
        self.assertEqual(result["larger_first"]["extra_wait"], 6 * 25)
        self.assertEqual(result["file_order"]["launch"], 14 * 10)
        self.invoke("idle", output=IDLE, start="dense", after=self.out / "capture.json")
        for old, new in ((b"bytes=26624", b"bytes=26623"), (b"0x10099800", b"0x100a0000"),
                         (b"part=1,order=0", b"part=0,order=0"), (b"page=131072", b"page=65536"),
                         (b"offset=2048,", b"offset=1024,"), (b"chunks=2", b"chunks=1"),
                         (b"join_lo=1020", b"join_lo=1030"), (b"launch_lo=1200", b"launch_lo=1040")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("dense", raw.replace(old, new, 1))

    def test_dense_tile_period_tracks_early_reads_and_per_band_probes(self):
        raw = dense_fixture(pipeline=True)
        result = runner.logs.verify("period-tile", raw)
        # Exact ROM identities distinguish linked placements, both use
        # the same arithmetic checks and probe tables on the wire.
        self.assertEqual(result, runner.logs.verify("period-tile-clear", raw))
        self.assertEqual([c["mode"] for c in result["cases"]],
                         ["serial", "tile", "retimed", "retimed", "tile", "serial"])
        self.assertEqual(result["serial"]["tile_early"], 0)
        self.assertEqual(result["tile"]["tile_early"], 47*64)
        self.assertEqual(result["saved"]["wall"], 0)
        self.assertEqual(len(result["splits"]), 50)
        self.assertEqual(result["splits"][0]["retimed_tile"], 33)
        self.assertEqual(result["retimed"]["hit_wait"]+result["retimed"]["miss_wait"],
                         result["retimed"]["extra_wait"])
        for old, new in ((b"scratch=1", b"scratch=2"), (b"early=0", b"early=47"),
                         (b"reads=48", b"reads=47"), (b"early=47", b"early=48"),
                         (b"drain=1", b"drain=2"), (b"winner_count=20", b"winner_count=19"),
                         (b"setup=65,probe=55", b"setup=64,probe=56"),
                         (b"pass=2,band=1,tile=33", b"pass=2,band=1,tile=29"),
                         (b"pass=1,band=1,tile=29", b"pass=1,band=1,tile=33")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("period-tile", raw.replace(old, new, 1))

    def test_lean_dense_checks_full_bands_and_charges_nested_pi_once(self):
        raw = dense_fixture(lean=True)
        result = runner.logs.verify("period-tile-lean", raw)
        self.assertFalse(result["stages_measured"])
        self.assertEqual(result["timing_scope"], "band")
        self.assertEqual(len(result["splits"]), 50)
        for case in result["cases"]:
            counts = case["counts"]
            self.assertEqual(case["total"], counts["compute"] + counts["pi_outside_compute"] + counts["other"])
            self.assertEqual(counts["hits"] + counts["misses"], 50)
            self.assertGreater(counts["misses"], 0)
            self.assertGreater(counts["nested_launch"], 0)
            for key in ("sp_in", "sp_out", "reduce", "run_wait", "setup_and_winner", "tile_setup"):
                self.assertNotIn(key, counts)
        with self.assertRaises(ValueError):
            runner.logs.verify("period-tile-clear", raw)
        for old, new in ((b"stages=absent", b"stages=measured"), (b"early=47", b"early=46"),
                         (b"winner=15", b"reduce=0,winner=15"), (b"launches=48", b"setup=0,launches=48"),
                         (b"tile=33,lo=600", b"tile=33,lo=499"),
                         (b"lo=600,hi=655", b"lo=600,hi=801")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("period-tile-lean", raw.replace(old, new, 1))

    def test_resident_activation_and_adjusted_probes(self):
        raw = dense_fixture(resident=True)
        result = runner.logs.verify("period-resident", raw)
        self.assertTrue(result["timing_usable"])
        self.assertEqual([c["activation"]["preload"] for c in result["cases"]],
                         [0, 1536, 1536, 1536, 1536, 0])
        self.assertEqual(result["splits"][0]["adjusted_tile"], 35)
        self.assertEqual(result["splits"][0]["retimed_tile"], 33)
        self.assertEqual(result["fixed_saved"]["with_activation"], -6)
        self.assertEqual(result["retiming_saved"]["with_activation"], 0)
        for mode in ("retimed", "resident", "adjusted"):
            p = result[mode]
            self.assertEqual(p["hits"]+p["misses"], 50)
            self.assertEqual(p["through_setup_and_case"], p["with_kernel_and_activation"] + p["setup_gap"])
            self.assertEqual(p["wall"], p["compute"] + p["pi_outside_compute"] + p["other"])
        for old, new in ((b"pc=0/8/16", b"pc=0/8/12"), (b"writeback=1536,preload=0", b"writeback=1536,preload=1536"),
                         (b"writeback=1536,preload=1536", b"writeback=1536,preload=0"),
                         (b"KERNEL,pass=0", b"KERNEL,pass=1"), (b"hi=4294967266", b"hi=4294967265"),
                         (b"lo=4294967276,hi=4294967280", b"lo=4294967261,hi=4294967265"),
                         (b"pass=1,band=1,tile=33", b"pass=1,band=1,tile=35"),
                         (b"pass=2,band=1,tile=35", b"pass=2,band=1,tile=33")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("period-resident", raw.replace(old, new, 1))

    def test_mixed_dense_head_separates_card_and_poll(self):
        result = self.invoke("head-sd", output=head_sd_fixture())["result"]
        self.assertTrue(result["timing_usable"] and result["trace_usable"])
        self.assertEqual(result["summary"]["dense_penalty"], 0)
        self.assertEqual(result["summary"]["wall_saved"], 55000-240)
        self.assertGreater(result["summary"]["guest_shift"], 13000)
        self.assertLess(result["summary"]["raw_shift_lo"], 0)
        self.assertGreater(result["summary"]["raw_shift_hi"], 0)
        self.assertEqual([len(c["trace"]["jobs"]) for c in result["cases"]], [33]*4)

    def test_window_fallback_earns_no_timing(self):
        window = runner.logs.q8_window_log
        raw = ("Q8PIPE,IMAGE,mode=fallback,boot=0x03071240,tuned=0x000f0028,fast_raw=0,trace_raw=0,ok=1\n"
               + window.PLAN + "\nMIX,UNSUPPORTED,reason=sc64_signature\n"
               "MIX,END,mode=fallback,cases=0,errors=0\nQ8PIPE,END,pass=1,errors=0\nQ8,END,pass=1,errors=0\n")
        result = runner.logs.verify("pi-window", raw.encode())
        self.assertFalse(result["timing_usable"] or result["trace_usable"])
        text = raw.replace(window.PLAN, window.FEEDBACK_WINDOW+"\n"+window.FEEDBACK_PLAN)
        result = runner.logs.verify("pi-feedback", text.encode())
        self.assertFalse(result["timing_usable"] or result["trace_usable"])
        text = raw.replace(window.PLAN, window.PRICED_WINDOW+"\n"+window.PRICED_PLAN)
        self.assertFalse(runner.logs.verify("pi-priced", text.encode())["timing_usable"])
        with self.assertRaises(ValueError):
            runner.logs.verify("pi-priced", text.replace("1350000", "1610483").encode())

    def test_priced_decisions_use_polled_wait_and_two_consecutive_losses(self):
        w = runner.logs.q8_window_log
        choose = w._priced_choice
        self.assertEqual(choose(8, 0, 1, 7, 65536), (8, 0, 0))
        self.assertEqual(choose(8, 0, 0, 7, 65537), (8, 0, 1))
        self.assertEqual(choose(8, 0, 1, 6, 147456), (7, 0, 0))
        self.assertEqual(choose(8, 0, 1, 6, 147457), (6, 0, 0))
        self.assertEqual(choose(7, 0, 1, 6, 81920), (7, 0, 0))
        self.assertEqual(choose(7, 0, 1, 6, 81921), (6, 0, 0))
        self.assertEqual(choose(6, 0, 1, 3, 210000), (6, 0, 0))
        self.assertEqual(choose(7, 3, 0, 7, 0), (8, 0, 1))
        self.assertEqual(choose(8, 0, 1, 7, 65537), (7, 0, 0))
        item = dict(case="w14", origin_count=2**32-2000000, guest_count=2174000,
                    wall_count=2174080, first_head=7, polls=[dict(hi=2000130)])
        row = ("MIX,FEEDBACK,case=w14,block=1,position=4,policy=priced,clean=0,strikes=1,"
               "issued=8,ready=7,wait=173870,target=2000000,decision_lo=174010,"
               "decision_hi=174070,next_n=7,next_clean=0,next_strikes=0,ok=1")
        self.assertEqual(w._priced(deque([row]), item, 14, 8, 0, 1), (7, 0, 0))
        self.assertEqual(item["feedback"]["decision_count"], 60)
        for before, after in [("173870","174000"), ("next_n=7","next_n=8"),
                              ("ready=7","ready=8"), ("174010","173999")]:
            with self.assertRaises(ValueError):
                w._priced(deque([row.replace(before, after)]), item, 14, 8, 0, 1)

    def test_window_feedback_uses_first_poll_and_full_poison_range(self):
        w = runner.logs.q8_window_log
        item = dict(case="w08", origin_count=2**32-150, guest_count=200,
                    wall_count=240, first_head=7)
        line = ("MIX,FEEDBACK,case=w08,block=1,position=0,policy=ready4,clean=0,issued=8,"
                "ready=7,decision_lo=60,decision_hi=80,next_n=7,next_clean=0,ok=1")
        self.assertEqual(w._feedback(deque([line]),item,8,8,0), (7,0))
        self.assertEqual(item["feedback"]["decision_count"],20)
        for bad in ("ready=8","decision_lo=40","next_n=8"):
            key = bad.split("=")[0]+"="
            row = ",".join(bad if x.startswith(key) else x for x in line.split(","))
            with self.assertRaises(ValueError):
                w._feedback(deque([row]),item,8,8,0)
        probe = (line.replace("w08","w12").replace("position=0","position=4")
                 .replace("clean=0,issued=8","clean=3,issued=7").replace("next_n=7","next_n=8"))
        self.assertEqual(w._feedback(deque([probe]),dict(item,case="w12"),12,7,3),(8,0))
        rows = ["MIX,WINDOW_ARM,case=w09,jobs=1,cart=0x03700000",
                "MIX,JOB,case=w09,index=0,expert=A,page=0,file_sector=4896,lba=5896,cart=0x03700000,bytes=131072",
                "MIX,PREFILL,case=w09,index=0,source_lba=5900,bytes=1048576,bad=0,guard=0,ok=1",
                "MIX,CHECK,case=w09,index=0,bytes=1048576,bad=0,guard=0,ok=1"]
        self.assertEqual(len(w._pages(deque(rows),"w09",1000,1,pattern="j")[0]),1)
        rows[-1] = rows[-1].replace("1048576","131072")
        with self.assertRaises(ValueError):
            w._pages(deque(rows),"w09",1000,1,pattern="j")

    def test_video_changes_only_target_quartets(self):
        w = runner.logs.q8_window_log
        a, b = (list(w.fragments({"dram":kind})) for kind in ("low","high"))
        self.assertEqual(len(a), 43)
        self.assertEqual(sum(band < 4 for band, *_ in a), 5)
        for (i,cart,dram,n),(j,other,alt,k) in zip(a,b,strict=True):
            self.assertEqual((i,cart,n), (j,other,k))
            self.assertEqual(alt-dram, 0x100000 if i<4 else (-0x100000 if i<8 else 0))
        starts = sorted(min(dram for i,_,dram,_ in a if i == band) for band in range(32))
        self.assertEqual(len(starts), 32)
        self.assertTrue(all(y-x >= 52224+32 for x,y in zip(starts,starts[1:])))

    def test_origin_quartets_match_low_bits_and_clear_display(self):
        w = runner.logs.q8_window_log
        seen = []
        for side,base in (("low",0x100000),("high",0x200000)):
            pi = list(w.fragments(dict(dram=side,origin_test=True)))
            seen.append(pi)
            self.assertEqual(pi[0][2],base)
            self.assertEqual(len(pi),43)
            starts = sorted(min(dram for i,_,dram,_ in pi if i == band) for band in range(32))
            self.assertGreaterEqual(starts[0]-16, 0x7f800)
            self.assertLessEqual(starts[-1]+52224+16,0x244000)
            self.assertTrue(all(y-x>=52224+32 for x,y in zip(starts,starts[1:])))
        for (i,cart,dram,n),(j,other,alt,k) in zip(*seen,strict=True):
            self.assertEqual((i,cart,n),(j,other,k))
            self.assertEqual(alt-dram,0x100000 if i<4 else (-0x100000 if i<8 else 0))

    def test_window_fragment_join_order_across_wrap(self):
        w = runner.logs.q8_window_log
        fragments = list(w.fragments())
        self.assertEqual(len(fragments), 43)
        self.assertEqual(fragments[29][:3], (22, 0x10087000+22*52224, 0x3b000+22*0xd000))
        self.assertEqual(sum(f[-1] for f in fragments), 32*52224)
        self.assertTrue(all(cart%131072+size <= 131072 for _, cart, _, size in fragments))
        origin = 2**32 - 50000
        def tick(t):
            return (origin+100+t) & w.MASK
        item = dict(origin_count=origin, post_count=100, first_poll=100+w.OBSERVE+20,
                    guest_count=100+w.OBSERVE+42, polls=[dict(head=7)])
        pi = []
        for i in range(43):
            start = i*30000+20 if i < 29 else w.SECOND+(i-29)*30000+20
            pi.append(dict(zip(w.PI_KEYS, [tick(start+n) for n in (0, 5, 10, 15, 29800)])))
        times = dict(stage_lo=tick(-500), stage_hi=tick(-250), first_done=pi[28]["join_hi"],
                     second_lo=tick(w.SECOND+2), second_done=pi[-1]["join_hi"],
                     observe_lo=tick(w.OBSERVE+3), second_late=20, observe_late=20)
        for field in ("second_late", "first_done", "observe_late"):
            with self.assertRaises(ValueError):
                w._join(dict(item), dict(times, **{field: 0}), [dict(f) for f in pi])
        w._join(item, times, pi)
        self.assertEqual((item["first_head"], item["first_sample"]), (7, w.OBSERVE+20))

    def test_dense_independent_bank_cut_and_wrap(self):
        result = self.invoke("head-banks", output=head_sd_fixture(True))["result"]
        self.assertTrue(result["timing_usable"] and result["trace_usable"])
        cases = result["cases"]
        self.assertEqual([len(c["trace"]["jobs"]) for c in cases], [39, 39, 51, 51, 51, 51, 39, 39])
        self.assertEqual(set(result["summary"]), {"s3", "d3", "s4", "d4"})
        for near, far in ((0, 1), (3, 2), (4, 5), (7, 6)):
            a, b = (cases[i]["layout"] for i in (near, far))
            self.assertEqual(a["sectors_per_window"], b["sectors_per_window"])
            self.assertEqual(sum(a["sectors_per_window"]), 2448)
            self.assertEqual([x ^ y for x, y in zip(a["destinations"], b["destinations"])],
                             [1 << 25]*3)

    def test_dense_bank_mutations(self):
        raw = head_sd_fixture(True)
        for old, new in ((b"cart=0x02800000", b"cart=0x00800000"),
                         (b"parts=4,jobs=51", b"parts=4,jobs=39"),
                         (b"d4_2,bank=2", b"d4_2,bank=0"),
                         (b"head=51", b"head=50"), (b"mode=image_c,cases=8", b"mode=image_c,cases=4"),
                         (b"status=0x80330033", b"status=0x80330027"),
                         (b"guard=0", b"guard=1"), (b"lost=0", b"lost=1")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("head-banks", raw.replace(old, new, 1))
        with self.assertRaises(ValueError):
            runner.logs.verify("head-sd", raw)

    def test_mixed_dense_head_rejects_alias_poll_or_order_errors(self):
        raw = head_sd_fixture()
        for old, new in ((b"cart=34865152", b"cart=33554432"),
                         (b"source_lba=104897", b"source_lba=104896"),
                         (b"guard=0", b"guard=1"), (b"control=0x0b", b"control=0x09"),
                         (b"MIX,POLL,case=overlap1,index=0,lo=64140", b"MIX,POLL,case=overlap1,index=0,lo=63900"),
                         (b"status=0x80210021", b"status=0x80218021"),
                         (b"head=33", b"head=32"), (b"stable=1", b"stable=0"),
                         (b"mode=retimed", b"mode=serial"), (b"slot_b=0x4a000", b"slot_b=0x4c000")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("head-sd", raw.replace(old, new, 1))

    def test_full_head_crosses_three_periods_then_merges_outside_wall(self):
        raw = dense_fixture(full=True)
        result = self.invoke("full-head", output=raw)["result"]
        self.assertEqual(result["rows"], 32000)
        self.assertEqual(len(result["splits"]), 196)
        self.assertEqual([c["mode"] for c in result["cases"]],
                         ["serial", "retimed", "retimed", "serial"])
        for case in result["cases"]:
            parts = case["counts"]
            self.assertEqual(parts["tile_launches"], 12000)
            self.assertEqual(sum(b["chunks"] for b in case["bands"]), 446)
            self.assertEqual(parts["hits"] + parts["misses"], 196)
            self.assertEqual(parts["through_merge"], case["total"] + 40)
            self.assertEqual(parts["merge"], 30)
            self.assertEqual(case["global"]["ties"], 125)
            self.assertEqual(case["total"], parts["compute"] + parts["pi_outside_compute"] + parts["other"])
        self.assertEqual(result["serial"]["with_prep_and_merge"], result["serial"]["with_prep"] + 40)

    def test_scattered_projection(self):
        raw = projection_fixture(True)
        result = self.invoke("pi-scatter", output=raw)["result"]
        self.assertTrue(result["trace_usable"])
        a,b = result["projection"][:2]
        self.assertEqual(len(b["trace"]["jobs"]),63)
        self.assertEqual(len(b["trace"]["recorder"]["from_open_ns"]),63)
        drift = raw.replace(b"tag=0x6202,lo=250070,hi=250090",
                            b"tag=0x6202,lo=250084,hi=250090",1)
        self.assertNotEqual(raw,drift)
        # Move only the printed marker delta, leaving the 63 jobs intact.
        part = next(r for r in drift.splitlines() if r.startswith(b"TE ")).split()[-1]
        delta = int(part.split(b":")[1])
        drift = drift.replace(part, b"4:%d:25090" % (delta-5),1)
        unaligned = runner.logs.verify("pi-scatter",drift)
        self.assertFalse(unaligned["trace_usable"])
        diag = unaligned["projection"][1]["trace"]
        self.assertIn("disjoint marker brackets",diag["problems"][0])
        self.assertEqual(diag["recorder"]["from_open_ns"],b["trace"]["recorder"]["from_open_ns"])
        def mapping(arm):
            return [(t["lba"],t["id"],t["cart"]) for t in arm["cross"]["descriptors"]]
        self.assertEqual(sorted(mapping(a)),mapping(b))
        self.assertNotEqual(mapping(a),mapping(b))
        self.assertEqual([t[0] for t in mapping(b)],list(range(101793,117921,256)))
        for old,new in ((b"index=0,id=11,",b"index=0,id=12,"),
                        (b"policy=u,",b"policy=s,"),(b"full=0,control=0x0b",b"full=1,control=0x0b"),
                        (b"head=82",b"head=18"),(b"events=255,jobs=63",b"events=255,jobs=62")):
            self.assertIn(old,raw)
            with self.assertRaises(ValueError):
                runner.logs.verify("pi-scatter",raw.replace(old,new,1))

    def test_projection_overlap_and_join(self):
        raw = projection_fixture()
        result = self.invoke("pi-projection", output=raw)["result"]
        self.assertEqual(result["rows"], 32000)
        self.assertEqual(result["projection_summary"]["b_minus_a"]["total"], 92)
        a, b = result["projection"][:2]
        self.assertIsNone(a["cross"])
        self.assertEqual(b["cross"]["pieces"], [45, 18])
        self.assertEqual(b["cross"]["first_ready"], 62)
        self.assertEqual(b["cross"]["reads"], 15)
        self.assertEqual(b["cross"]["descriptors"][57]["slot"], 56)
        self.assertEqual(b["post"]["tail"], 90)
        self.assertEqual(sum(b["costs"].values()), b["total"])
        from codesign.event_sim.v6_projection_score import score, MS
        plan = {k: [dict(d, file_sector=d["lba"]-100001) for d in b[name]["descriptors"]]
                for k, name in (("projection", "cross"), ("post", "post"))}
        timing = dict(pre_choose=14, post8=dict(total=100),
                      sweeps=[dict(added=96, tail_after_chooser=80, pressure=6)]*2)
        report = score(result, timing, plan)
        self.assertEqual(report["metrics"]["min_first_ready"], 62)
        self.assertEqual(report["metrics"]["residual_ms"], -4*MS)
        self.assertEqual(report["rows"][1]["cross"]["wait_after_first"], 15)
        plan["projection"][0]["cart"] += 128
        with self.assertRaises(ValueError):
            score(result, timing, plan)

    def test_projection_rejects_broken_transport_or_arithmetic(self):
        raw = projection_fixture()
        for old, new in ((b"first=19,tail=82", b"first=19,tail=18"),
                         (b"stage1_lo=4294967223", b"stage1_lo=4294967227"),
                         (b"lo=250045", b"lo=250030"),
                         (b"raw=0x80120012", b"raw=0x80128012"),
                         (b"head=81", b"head=82"),
                         (b"id=556,slot=0", b"id=556,slot=1"),
                         (b"lba=104897,cart=0x3700000", b"lba=104898,cart=0x3700000"),
                         (b"lower=0x02f1fe00", b"lower=0x036ffe00"),
                         (b"confirm_hi=250070", b"confirm_hi=250080"),
                         (b"cases=4,errors=0", b"cases=3,errors=0"),
                         (b"winner=15,value_bits=0x42c975fc", b"winner=16,value_bits=0x42c975fc")):
            with self.subTest(old=old):
                self.assertIn(old, raw)
                with self.assertRaises(ValueError):
                    runner.logs.verify("pi-projection", raw.replace(old, new, 1))

    def test_full_packet_control_retime_and_merge(self):
        raw = dense_fixture(full=True, resident=True, packet=True)
        result = self.invoke("full-packet", output=raw)["result"]
        for invalid in (b"Q8,EXTRA\n" + raw, raw[raw.index(b"Q8PIPE,PREP"):]):
            with self.assertRaises(ValueError):
                runner.logs.verify("full-packet", invalid)
        self.assertEqual([c["mode"] for c in result["cases"]], list("abccba"))
        self.assertEqual(result["rows"], 32000)
        self.assertEqual(len(result["splits"]), 196)
        for case in result["cases"]:
            self.assertEqual(case["activation"]["preload"], 1536)
            self.assertEqual(case["global"]["ties"], 125)
            self.assertEqual(len(case["probes"]), 196)
            self.assertEqual(sum(len(b["parts"]) for b in case["bands"]), 446)
        for key in ("wall", "with_prep_kernel_activation_and_merge"):
            self.assertEqual(result["saved"][key],
                             result["packet_saved"][key]+result["retiming_saved"][key])
        for old, new in ((b"b=biased_adjusted", b"b=biased_retimed"),
                         (b"pass=1,band=1,tile=35", b"pass=1,band=1,tile=39"),
                         (b"pass=2,band=193,tile=39", b"pass=2,band=193,tile=35"),
                         (b"pass=3,band=5,tile=48", b"pass=3,band=5,tile=47"),
                         (b"writeback=1536,preload=1536", b"writeback=1536,preload=0"),
                         (b"pass=5,ties=125,ok=1", b"pass=5,ties=125,ok=0")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("full-packet", raw.replace(old, new, 1))

    def test_packet_retry_only_after_eligible_busy_read(self):
        raw = dense_fixture(full=True, resident=True, retry=True)
        result = self.invoke("packet-retry", output=raw)["result"]
        self.assertEqual([c["mode"] for c in result["cases"]], list("cdeedc"))
        for c in result["cases"]:
            cost = c["counts"]
            self.assertEqual(len(c["probes"]), 196)
            self.assertEqual(cost["probe_count"], 196*55 + 10*cost["retries"])
            self.assertEqual(cost["retry_count"], 55*cost["retries"])
            if c["mode"] == "e":
                self.assertGreater(cost["retry_hits"], 0)
                self.assertGreater(cost["retries"], cost["retry_hits"])
            else:
                self.assertEqual(cost["retries"], 0)
        self.assertEqual(result["saved"]["wall"],
                         result["retry_saved"]["wall"] + result["single_saved"]["wall"])
        for old, new in ((b"c=control", b"c=alternate_single"),
                         (b"RETRY,pass=2,band=1", b"PROBE,pass=2,band=1"),
                         (b"RETRY,pass=2,band=1,tile=40", b"RETRY,pass=2,band=1,tile=39"),
                         (b"lo=510,hi=520,status=1,result=busy", b"lo=510,hi=520,status=0,result=hit"),
                         (b"lo=510,hi=520", b"lo=510,hi=600"),
                         (b"lo=510,hi=520", b"lo=499,hi=520"),
                         (b"pass=1,band=1,tile=40", b"pass=1,band=1,tile=39")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("packet-retry", raw.replace(old, new, 1))

    def test_packet_layout_retains_retry_rules(self):
        raw = dense_fixture(full=True, resident=True, retry=True)
        result = self.invoke("packet-layout", output=raw)["result"]
        self.assertEqual(result, runner.logs.verify("packet-retry", raw))
        with self.assertRaises(ValueError):
            runner.logs.verify("packet-layout", raw.replace(b"pass=1,band=1,tile=40",
                                                           b"pass=1,band=1,tile=39", 1))

    def test_packet_path_same_primary_for_both_controls(self):
        raw = dense_fixture(full=True, resident=True, path=True)
        result = self.invoke("packet-path", output=raw)["result"]
        self.assertEqual([c["mode"] for c in result["cases"]], list("fceecf"))
        self.assertEqual(result["fast_saved"]["wall"] + result["saved"]["wall"],
                         result["total_saved"]["wall"])
        for i, j in ((0,1), (5,4)):
            self.assertEqual([p["tile"] for p in result["cases"][i]["probes"]],
                             [p["tile"] for p in result["cases"][j]["probes"]])
        for old, new in ((b"PATH_PLAN", b"RETRY_PLAN"),
                         (b"pass=1,band=1,tile=39", b"pass=1,band=1,tile=40"),
                         (b"RETRY,pass=2", b"RETRY,pass=1")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("packet-path", raw.replace(old, new, 1))

    def test_packet_fixed_controls_and_no_retry(self):
        raw = dense_fixture(full=True, resident=True, fixed=True)
        result = self.invoke("packet-fixed", output=raw)["result"]
        self.assertEqual([c["mode"] for c in result["cases"]], list("cdppdc"))
        self.assertTrue(all(not s["retry_tile"] for s in result["splits"]))
        self.assertEqual(result["p"]["retries"], 0)
        self.assertEqual(result["single_saved"]["wall"] + result["primary_saved"]["wall"],
                         result["saved"]["wall"])
        for old, new in ((b"p=primary", b"p=primary_retry"),
                         (b"PROBE,pass=2,band=2", b"RETRY,pass=2,band=2"),
                         (b"pass=2,band=5,tile=1,", b"pass=2,band=5,tile=48,")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("packet-fixed", raw.replace(old, new, 1))

    def test_packet_scope_pairing_and_interaction(self):
        from codesign.event_sim.q8_packet_scope import score
        result = self.invoke("packet-scope", output=scope_fixture())["result"]
        self.assertEqual(len(result["cases"]), 16)
        comparison = score(result)
        self.assertEqual(comparison["metrics"]["quiet_bands_lean"], 20)
        self.assertEqual(comparison["metrics"]["overlap_bands_lean"], 21)
        self.assertEqual(comparison["metrics"]["lean_interaction"], 1)
        self.assertEqual(comparison["metrics"]["quiet_stages_reduce"], 1)
        self.assertEqual(comparison["metrics"]["quiet_bands_unsampled"], 14)
        self.assertEqual(comparison["controls"]["f1"]["busy"], {"11":8, "00":16})
        result["cases"][-1] = result["cases"][0]
        with self.assertRaises(ValueError):
            score(result)

    def test_packet_scope_rejects_misordered_or_corrupt_runs(self):
        raw = scope_fixture()
        for old, new in ((b"arm=f0", b"arm=c0"), (b"tile=22,", b"tile=23,"),
                         (b"pi_in=0x0", b"pi_in=0x1"), (b"pi_in=0x1", b"pi_in=0x4"),
                         (b"join_lo=4294967274", b"join_lo=333"),
                         (b"join_lo=322", b"join_lo=320"),
                         (b"in_hi=4294967294", b"in_hi=4"),
                         (b"pass=4,band=3,run=scope", b"pass=4,band=3,run=ref"),
                         (b"logit_bits=0", b"logit_bits=1"), (b"winner=31", b"winner=15"),
                         (b"0x5b060012", b"0x5b000000"), (b"runs=32", b"runs=31")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("packet-scope", raw.replace(old, new, 1))

    def test_packet_scope_fallback_cannot_be_scored(self):
        from codesign.event_sim.q8_packet_scope import score
        raw = scope_fixture().replace(b"mode=image_c", b"mode=fallback")
        raw = raw.replace(b"data=0x000f0028", b"data=0x03071240")
        for stamp in (b"0x5b060080", b"0x5b060012", b"0x5b000001", b"0x5b000000", b"0x08000000"):
            raw = raw.replace(stamp, b"0")
        fallback = runner.logs.verify("packet-scope", raw)
        self.assertFalse(fallback["timing_usable"])
        with self.assertRaises(ValueError):
            score(fallback)

    def test_full_resident_repeats_and_global_merge(self):
        raw = dense_fixture(full=True, resident=True)
        result = self.invoke("full-resident", output=raw)["result"]
        self.assertEqual([c["mode"] for c in result["cases"]], ["retimed", "adjusted", "adjusted", "retimed"])
        self.assertEqual(result["rows"], 32000)
        self.assertEqual(len(result["splits"]), 196)
        for c in result["cases"]:
            counts = c["counts"]
            self.assertEqual(counts["kernel_to_merge"], c["total"] + 80)
            self.assertEqual(counts["hits"] + counts["misses"], 196)
            self.assertEqual(c["global"]["ties"], 125)
        for mode in ("retimed", "adjusted"):
            p = result[mode]
            self.assertEqual(p["with_prep_and_activation"] + 40, p["with_prep_activation_and_merge"])
            self.assertEqual(p["with_prep_kernel_activation_and_merge"], p["with_prep_and_activation"] + 50)
        for old, new in ((b"pass=1,band=193,tile=35", b"pass=1,band=193,tile=33"),
                         (b"pass=3,band=193,tile=33", b"pass=3,band=193,tile=35"),
                         (b"ties=125", b"ties=124"), (b"ACT,pass=1,mode=adjusted", b"ACT,pass=1,mode=retimed"),
                         (b"lo=250010,hi=250040", b"lo=249998,hi=250028")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("full-resident", raw.replace(old, new, 1))

    def test_full_head_rejects_merge_errors_and_wrong_repeat(self):
        raw = dense_fixture(full=True)
        for old, new in ((b"lo=250010,hi=250040", b"lo=249999,hi=250029"),
                         (b"hi=250040", b"hi=250050"), (b"winner=15,value_bits", b"winner=271,value_bits"),
                         (b"ties=125", b"ties=250"), (b"ties=125,ok=1", b"ties=125,ok=0"),
                         (b"value_bits=0x42c975fc", b"value_bits=0x42c975fd"),
                         (b"pass=1,band=193,tile=33", b"pass=1,band=193,tile=23")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("full-head", raw.replace(old, new, 1))

    def test_period_has_every_split_twice(self):
        self.assertEqual(runner.ROM_LIMIT, 0x1968000)
        raw = dense_fixture(period=True)
        result = self.invoke("period", output=raw)["result"]
        splits = result["splits"]
        self.assertEqual(len(splits), 50)
        self.assertEqual(sorted(s["second_bytes"] for s in splits),
                         sorted([i*2048 for i in range(1, 26)] * 2))
        self.assertEqual(sum(r["hits"] for r in splits), result["checkpoint"]["hits"]*2)
        self.assertEqual(sum(b["chunks"] for b in result["cases"][0]["bands"]), 114)
        self.invoke("idle", output=IDLE, start="period", after=self.out / "capture.json")
        for old, new in ((b"bands=64", b"bands=8"), (b"band=63,slot=1", b"band=63,slot=0"),
                         (b"tile=37", b"tile=38"), (b"tile=26", b"tile=27")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("period", raw.replace(old, new, 1))

    def test_display_only_checkpoint(self):
        raw = dense_fixture(checkpoint=True)
        result = self.invoke("checkpoint-text", output=raw)["result"]
        self.assertEqual(result, runner.logs.verify("checkpoint", raw))
        self.invoke("idle", output=IDLE, start="checkpoint-text", after=self.out / "capture.json")

    def test_single_probe_dense_pipeline(self):
        raw = dense_fixture(checkpoint=True)
        result = self.invoke("checkpoint", output=raw)["result"]
        arm = result["checkpoint"]
        self.assertEqual((arm["hits"], arm["misses"]), (4, 2))
        self.assertEqual(arm["nested_wait"], 4*25)
        self.assertEqual(arm["nested_launch"], 4*10)
        self.assertEqual(arm["probe_control"], 6*55 - 4*35)
        self.assertEqual(arm["extra_occupied"]-arm["extra_exposed"], 4*165)
        self.assertEqual(arm["other"] + arm["wait"] + arm["launch"] +
                         arm["compute_without_probe"] + arm["probe_control"], arm["wall"])
        self.invoke("idle", output=IDLE, start="checkpoint", after=self.out / "capture.json")
        for old, new in ((b"tile=29", b"tile=30"), (b"status=0,result=hit", b"status=1,result=hit"),
                         (b"status=1,result=busy", b"status=4,result=busy"),
                         (b"lo=600,hi=655", b"lo=600,hi=644"),
                         (b"lo=600,hi=655", b"lo=499,hi=599"),
                         (b"status=0,result=hit", b"status=1,result=busy"),
                         (b"status=1,result=busy", b"status=0,result=hit")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("checkpoint", raw.replace(old, new, 1))

    def test_tuned_pipe_profile_is_checked_per_pass(self):
        raw = pipe_fixture(tuned=True)
        data = self.invoke("tuned", output=raw)["result"]
        self.assertEqual(data["mode"], "image_c")
        self.assertTrue(data["timing_usable"])
        self.invoke("idle", output=IDLE, start="tuned", after=self.out / "capture.json")
        for old, new in ((b"0x5b060012", b"0x5b000012"), (b"0x5b000001", b"0x5b060001"),
                         (b"0x08000000", b"0x88000000"), (b"0x5b060080", b"0x5b000080"),
                         (b"data=0x000f0028", b"data=0x03071240"), (b"lat=64", b"lat=65"),
                         (b"restored=0x03071240", b"restored=0x000f0028")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("tuned", raw.replace(old, new, 1))
        with self.assertRaises(ValueError):
            runner.logs.verify("tuned", pipe_fixture())
        with self.assertRaises(ValueError):
            runner.logs.verify("pipe", raw)

    def test_pipe_rejects_misordered_schedule_and_numeric_faults(self):
        raw = pipe_fixture()
        for old, new in ((b"slot=0", b"slot=1"), (b"winner=15", b"winner=31"),
                         (b"pass=1,mode=overlap", b"pass=1,mode=serial"),
                         (b"sp_status=0x3", b"sp_status=0x43"), (b"wait=100", b"wait=99"),
                         (b"bytes=0,", b"bytes=1,"), (b"logit_bits=0", b"logit_bits=3"),
                         (b"join_status=0x1", b"join_status=0x4"), (b"reduce=32", b"reduce=60"),
                         (b"slot_b=0x4a000", b"slot_b=0x2f800"), (b"total=30", b"total=31"),
                         (b"launch_lo=130,", b"launch_lo=127,"), (b"Q8PIPE,END", b"Q8,END")):
            with self.subTest(old=old):
                changed = raw.replace(old, new, 1)
                self.assertNotEqual(raw, changed)
                with self.assertRaises(ValueError):
                    runner.logs.verify("pipe", changed)

    def test_stream_fixed_gap_prediction(self):
        raw = stream_fixture(pace=True)
        result = self.invoke("pace", output=raw)["result"]
        self.assertEqual([v["clean"] for v in result["summary"].values()], [4]*4)
        t = result["summary"]
        self.assertGreater(t["wide"]["gap_ns"], t["short"]["gap_ns"])
        self.assertEqual(t["wide"]["error_ns"], t["wide"]["dat_ns"] - 549180)
        self.assertAlmostEqual(t["short"]["error_ns"], t["short"]["dat_ns"] + t["short"]["gap_ns"] - 610490)
        self.assertEqual(t["wide"]["in_target"], 28)
        self.assertEqual(t["short"]["in_target"], 28)
        self.invoke("idle", output=IDLE, start="pace", after=self.out / "capture.json")
        for old, new in ((b"delay_us=80", b"delay_us=20"), (b"poll_us=4,on", b"poll_us=5,on"),
                         (b"adjacent=0", b"adjacent=1"), (b"paced=1", b"paced=0")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("pace", raw.replace(old, new, 1))

    def test_stream_separates_publication_and_head(self):
        raw = stream_fixture()
        result = self.invoke("stream", output=raw)["result"]
        self.assertEqual(len(result["cases"]), 32)
        self.assertEqual(len(result["summary"]), 8)
        for entry in result["summary"]:
            self.assertEqual(entry["clean"], 2)
            self.assertEqual(entry["later_count"], 280 if entry["paced"] else 375)
            self.assertEqual(entry["excluded_gap_count"], 7*2520 if entry["paced"] else 0)
            self.assertEqual(entry["mean_later_dat_ns"], 3840)
        self.invoke("idle", output=IDLE, start="stream", after=self.out / "capture.json")
        # Two completions in one observation must share the same interval.
        batch = raw.replace(b"0x88018008", b"0x88008008", 2)
        out = runner.logs.verify("stream", batch)["cases"][0]
        self.assertEqual(out["releases"][0], out["releases"][1])
        self.assertEqual(out["batches"][0], 2)

    def test_stream_rejects_malformed_poll_publication_or_recorder(self):
        raw = stream_fixture()
        for old, new in ((b"prefill_job=8", b"prefill_job=0"), (b"paced=1", b"paced=0"),
                         (b"0x88008008", b"0x88098008"), (b"tail=8", b"tail=1"),
                         (b"0x80080008", b"0x80070008"), (b"0x88018008", b"0x88028008"),
                         (b"events=34", b"events=35"), (b"poll_us=50", b"poll_us=4")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("stream", raw.replace(old, new, 1))

    def test_restart_equal_sectors_and_poll_wrap(self):
        raw = restart_fixture()
        decoded = runner.logs.verify("sd-restart", raw)
        self.assertTrue(decoded["trace_usable"])
        self.assertEqual(len(decoded["cases"]), 12)
        for item in decoded["cases"]:
            self.assertEqual(len(item["groups"]), 8)
            self.assertEqual(sum(x["span_ns"] for x in item["groups"]), item["center_ns"])
            self.assertEqual(item["jobs"], len(item["trace"]["jobs"]))
            self.assertEqual(item["polls"][0]["head"], 0)
        self.assertEqual(decoded["summary"]["b64"]["center_per_extra_vs_128"], 3000)
        self.assertEqual(decoded["summary"]["a128"]["wall_per_extra_vs_256"], 3000)
        for old, new in ((b"unit=256", b"unit=128"), (b"guard_bad=0", b"guard_bad=1"),
                         (b"offset=7344", b"offset=4896"), (b"0x800b000b", b"0x800b800b"),
                         (b"0x8800800b", b"0x8800800a"), (b"readback=1", b"readback=0"),
                         (b"bad=0,ok=1", b"bad=1,ok=1"), (b"stage_hi=", b"stage_hi=8")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("sd-restart", raw.replace(old, new, 1))

    def test_phase_forward_reverse_and_prefix(self):
        raw = restart_fixture(phase=True)
        result = runner.logs.verify("sd-phase", raw)
        self.assertTrue(result["trace_usable"])
        self.assertEqual(len(result["cases"]), 32)
        for i, c in enumerate(result["cases"]):
            self.assertEqual(c["arm"], i % 16)
            self.assertEqual(c["source"], "ab"[i//16])
            self.assertEqual(c["k"]+2048+c["tail"], 2448)
            self.assertEqual([g["sector"] for g in c["groups"]], [c["k"]+n*256 for n in range(8)])
            self.assertEqual(c["center_ns"], sum(g["span_ns"] for g in c["groups"]))
            self.assertNotIn("tail68_ns", c)
        self.assertEqual(result["summary"]["b204"]["center_dat_delta_vs_144"], 0)
        for old, new in ((b"k=144,tail=256", b"k=145,tail=255"), (b"arm=15", b"arm=0"),
                         (b"tail=196", b"tail=197"), (b"jobs=10,setup", b"jobs=11,setup"),
                         (b"0x800a000a", b"0x800a800a"), (b"case=b144_0", b"case=a144_0")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("sd-phase", raw.replace(old, new, 1))

    def test_phase_holdout_boundaries_and_source_identity(self):
        raw = restart_fixture(holdout=True)
        result = runner.logs.verify("sd-phase-holdout", raw)
        self.assertTrue(result["trace_usable"])
        self.assertEqual(len(result["cases"]), 24)
        self.assertEqual([f["bundle"] for f in result["files"]], list("abcdef"))
        self.assertEqual([c["case"] for c in result["cases"][-4:]],
                         ["f144_0", "f160_1", "f160_2", "f144_3"])
        self.assertEqual(sum(s["clean_traces"] for s in result["summary"].values()), 24)
        self.assertEqual(result["summary"]["f160"]["raw_delta_vs_144"], 0)
        for old, new in ((b"offset=17136", b"offset=14688"), (b"case=c144_0", b"case=b144_0"),
                         (b"case=f160_1,source=f", b"case=f160_1,source=a"),
                         (b"bundle=e,lba=27033", b"bundle=e,lba=24585"),
                         (b"case=e144_3,source=e,arm=3", b"case=e144_3,source=e,arm=2")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("sd-phase-holdout", raw.replace(old, new, 1))

    def test_phase_holdout_preflight_stops_before_timing(self):
        sd, r = runner.logs.q8_sd_log, runner.logs.q8_sd_restart
        raw = "\n".join([sd.BOOT, r.HOLDOUT_PLAN, "SDOV,PHASE_ERROR,source=d,reason=extent",
                         "SDOV,UNSUPPORTED,reason=extent", sd.FALLBACK, ""]).encode()
        result = runner.logs.verify("sd-phase-holdout", raw)
        self.assertFalse(result["timing_usable"])
        self.assertEqual(result["preflight"]["source"], "d")
        with self.assertRaises(ValueError):
            runner.logs.verify("sd-phase-holdout", raw.replace(b"source=d", b"source=z"))
        with self.assertRaises(ValueError):
            runner.logs.verify("sd-phase-holdout", raw.replace(b"reason=extent", b"reason=file_open", 1))

    def test_crossed_phase_checks_real_addresses_and_splits(self):
        raw = restart_fixture(crossed=True)
        result = runner.logs.verify("sd-phase-cross", raw)
        self.assertEqual(len(result["cases"]), 16)
        self.assertTrue(result["trace_usable"])
        self.assertEqual(result["summary"]["a_effects"]["center_dat_interaction"], 0)
        self.assertEqual(result["summary"]["b_effects"]["raw_cart_at_204"], 0)
        for c in result["cases"]:
            self.assertEqual(c["center_cart"], c["stage_base"]+c["k"]*512)
            self.assertEqual(c["stage_end"]-c["stage_base"], 2448*512)
        for old, new in ((b"stage_base=0x02018800", b"stage_base=0x02020000"),
                         (b"stage_end=0x02159800", b"stage_end=0x02159a00"),
                         (b"center_lba=17385", b"center_lba=17445"),
                         (b"center_cart=0x02032000", b"center_cart=0x02039800"),
                         (b"pi_reads=30", b"pi_reads=20"), (b"readback_pi=20", b"readback_pi=19"),
                         (b"k=204,d=144", b"k=204,d=204")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("sd-phase-cross", raw.replace(old, new, 1))

    def test_phase_bad_trace_loses_matching_contrast(self):
        raw = restart_fixture(phase=True).replace(b"5:32:3", b"5:32:2", 1)
        decoded = runner.logs.verify("sd-phase", raw)
        self.assertFalse(decoded["trace_usable"])
        self.assertNotIn("center_dat_delta_vs_144", decoded["summary"]["a145"])
        self.assertEqual(decoded["summary"]["b145"]["center_dat_delta_vs_144"], 0)

    def test_restart_partial_recorder_preserves_cpu_wall(self):
        raw = restart_fixture().replace(b"5:32:3", b"5:32:2", 1)
        self.assertNotEqual(raw, restart_fixture())
        result = runner.logs.verify("sd-restart", raw)
        self.assertFalse(result["trace_usable"])
        self.assertEqual(result["summary"]["a256"]["wall_count"], 33000)
        self.assertNotIn("center_count", result["summary"]["a256"])
        self.assertNotIn("center_per_extra_vs_256", result["summary"]["a64"])

    def test_engine_recorder_and_poll_domains(self):
        data = self.invoke("engine", output=engine_fixture())["result"]
        self.assertEqual(len(data["cases"]), 12)
        c = data["cases"][1]
        self.assertEqual(tuple(c["release_count"]), (290, 600))
        self.assertEqual(c["post_to_observation_count"], 575)
        self.assertEqual(c["trace"]["dat"]["occupied_ns"], 5000)
        self.assertEqual(c["trace"]["clock_stop"]["occupied_ns"], 500)
        self.assertEqual(c["trace"]["dat_end_to_dma_end_ns"], 500)
        self.assertLess(c["trace"]["release_tail_ns"][0], 0)
        self.assertGreater(c["trace"]["release_tail_ns"][1], 0)
        self.assertEqual(data["summary"]["stock16"]["clean_traces"], 2)
        self.invoke("idle", output=IDLE, start="engine", after=self.out / "capture.json")

    def test_engine_bad_completion_or_wrong_transfer(self):
        raw = engine_fixture()
        for old, new in ((b"0x80008001", b"0x80010001"), (b"0x80010001", b"0x80018001"),
                         (b"0x00000073", b"0x40000073"), (b"0x80000073", b"0x00000073"),
                         (b"reg=0x8810", b"reg=0x8812"), (b"vi_in=179", b"vi_in=180"),
                         (b"sectors=16", b"sectors=1"), (b"lo=194", b"lo=499"),
                         (b"control=0x09\nTE", b"control=0x15\nTE"), (b"5:50:0 ", b""),
                         (b"clear=1", b"clear=0"), (b"distinct=1", b"distinct=0")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("engine", raw.replace(old, new, 1))

    def test_engine_missing_edges_do_not_become_zero_cost(self):
        raw = engine_fixture().replace(b"5:50:0 ", b"0:50:0 ")
        data = runner.logs.verify("engine", raw)
        self.assertEqual(data["summary"]["list1"]["off_count"], 600)
        self.assertEqual(data["summary"]["stock16"]["clean_traces"], 0)
        self.assertIsNone(data["summary"]["list16"]["release_tail_ns"])
        self.assertTrue(data["cases"][1]["trace"]["problems"])
        sd = runner.logs.q8_sd_log
        raw = "\n".join([sd.BOOT, runner.logs.q8_sd_engine.PLAN,
                         "SDOV,UNSUPPORTED,reason=sc64_signature", sd.FALLBACK, ""])
        self.assertFalse(runner.logs.verify("engine", raw.encode())["timing_usable"])

    def test_resident_setup_is_charged_only_once(self):
        raw = sd_fixture(resident=True)
        result = self.invoke("sd-resident", output=raw)["result"]
        arms = result["summary"]["hybrid"]
        self.assertEqual(arms["saved"], 0)
        self.assertEqual(arms["resident"]["activation_count"], 203)
        self.assertEqual(arms["base"]["sp_activation_requests"], 576)
        self.assertEqual(arms["resident"]["sp_activation_bytes"], 1536)
        self.assertEqual(arms["resident"]["with_setup_count"]-arms["base"]["with_setup_count"], 203)
        self.invoke("idle", output=IDLE, start="sd-resident", after=self.out / "capture.json")
        for a, b in ((b"setup_end=4294966323", b"setup_end=4294966119"), (b"id=resident", b"id=base"),
                     (b"activation_bytes=1536", b"activation_bytes=512")):
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-resident", raw.replace(a, b, 1))

    def test_live_reducer_keeps_lookahead_in_both_arms(self):
        raw = sd_fixture(live=True)
        data = self.invoke("sd-live", output=raw)["result"]
        self.assertEqual([c["reducer"] for c in data["cases"]], ["base", "live", "live", "base"])
        self.assertEqual(data["summary"]["hybrid"]["saved"], 0)
        for c in data["cases"]:
            self.assertEqual(c["launch_ids"], list(range(1, 28)))
        self.invoke("idle", output=IDLE, start="sd-live", after=self.out / "capture.json")
        for a, b in ((b"case=live1,id=live", b"case=live1,id=base"),
                     (b"lookahead=all", b"lookahead=live"), (b"RSP_LOOK,case=base0", b"BAD")):
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-live", raw.replace(a, b, 1))

    def test_every_sd_status_read_brackets_release_even_across_wrap(self):
        raw = sd_fixture(scan=True)
        result = self.invoke("sd-scan", output=raw)["result"]
        self.assertTrue(result["trace_usable"])
        for c in result["cases"]:
            self.assertEqual(c["poll_spans"][0]["state"], 11)
            self.assertEqual(c["release_brackets"][-1]["lower"], 15000)
            self.assertEqual(c["release_brackets"][-1]["upper"], 20006)
            if c["watch"]["on"]:
                job = c["trace"]["jobs"][-1]
                self.assertTrue(job["old_head_after_close"])
                self.assertGreater(job["release_delay_count"][0], 3000)
        self.invoke("idle", output=IDLE, start="sd-scan", after=self.out / "capture.json")
        for a, b in [(b"0x8b00800b", b"0x8b01800b"), (b"0x800b000b", b"0x800a000b"),
                     (b"lo=19994", b"lo=19995"), (b"hi=14992", b"hi=14993"),
                     (b"index=0,lo=14990", b"index=1,lo=14990")]:
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-scan", raw.replace(a, b, 1))

    def test_order_tracks_sources_separately_from_slot_ownership(self):
        raw = duo_fixture(order=True)
        result = self.invoke("sd-order", output=raw)["result"]
        self.assertEqual(result["cases"][1]["sources"], ["b", "a"])
        self.assertEqual([s["source"] for s in result["cases"][1]["gate_spans"]], ["b", "a"])
        self.assertEqual(result["summary"]["reverse"]["saved_vs_forward"], 0)
        self.invoke("idle", output=IDLE, start="sd-order", after=self.out / "capture.json")
        for a, b in [(b"source=b,offset=4896", b"source=a,offset=4896"),
                     (b"source_lba=8993", b"source_lba=6545"), (b"repeat_bad=0", b"repeat_bad=1"),
                     (b"winners=0001", b"winners=0100"), (b"ram=0xa0416000", b"ram=0xa01b0000"),
                     (b"code1=0x800a4de0", b"code1=0x800a41a0"),
                     (b"input=gated", b"input=base"), (b"after=43", b"after=42")]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                runner.logs.verify("sd-order", raw.replace(a, b, 1))

    def test_gated_look_dispatch_and_per_source_activity(self):
        raw = duo_fixture(active=True)
        result = self.invoke("sd-gated-look", output=raw)["result"]
        self.assertEqual([c["look_count"] for c in result["cases"]], [0, 54, 54, 0])
        self.assertEqual(result["summary"]["serial"]["saved_vs_serial"], 0)
        self.assertGreater(result["summary"]["look"]["saved_vs_serial"], 0)
        self.assertEqual(result["cases"][2]["upstream"]["b"]["code_nonzero"], 250)
        self.invoke("idle", output=IDLE, start="sd-gated-look", after=self.out / "capture.json")
        for a, b in [(b"look=0", b"look=1"), (b"look=1", b"look=0"),
                     (b"lba=11440", b"lba=8992"), (b"code_nonzero=250", b"code_nonzero=240"),
                     (b"winners=00", b"winners=01"), (b"repeat_bad=0", b"repeat_bad=1"),
                     (b"input=gated", b"input=base"), (b"first_ack=1428", b"first_ack=1300")]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                runner.logs.verify("sd-gated-look", raw.replace(a, b, 1))
        unavailable = b"\n".join(raw.splitlines()[:7]+[b"SDOV,UNSUPPORTED,reason=gated_window_unavailable",
                                                      runner.logs.q8_sd_log.FALLBACK.encode(), b""])
        self.assertFalse(runner.logs.verify("sd-gated-look", unavailable)["timing_usable"])

    def test_gated_look_watch_serial_eligibility_and_recorder(self):
        raw = duo_fixture(active=True, watch=True)
        result = self.invoke("sd-gated-look-watch", output=raw)["result"]
        self.invoke("idle", output=IDLE, start="sd-gated-look-watch", after=self.out / "capture.json")
        self.assertTrue(result["trace_usable"])
        self.assertEqual([len(p["jobs"]) for p in result["contrasts"]], [22, 22])
        self.assertEqual(result["recorder_effect"]["interaction"], dict(wall=0, head=0))
        for c in result["cases"]:
            self.assertTrue(c["head21"]["eligible"])
            self.assertEqual(c["head21"]["carried"], c["arm"] == "look")
        for a, b in [(b"record=0101/1010", b"record=0101/0101"),
                     (b"code0=0x800a61a0", b"code0=0x800a41a0"),
                     (b"serial3,on=1", b"serial3,on=0"), (b"fast_ok=1", b"fast_ok=0"),
                     (b"min_words=2", b"min_words=0"), (b"repeat_bad=0", b"repeat_bad=1"),
                     (b"look=0", b"look=1"), (b"offset=7344", b"offset=4896")]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                runner.logs.verify("sd-gated-look-watch", raw.replace(a, b, 1))

    def test_tail_release_requires_actual_eligible_test_and_nonoverlap(self):
        raw = duo_fixture(release=True)
        result = self.invoke("sd-tail-release", output=raw)["result"]
        self.invoke("idle", output=IDLE, start="sd-tail-release", after=self.out / "capture.json")
        self.assertTrue(result["trace_usable"])
        self.assertEqual([c["release"]["release_band"] for c in result["cases"]], [27,28,28,28,28,27])
        self.assertLess(result["summary"]["after"]["saved_vs_early"], -4218000)
        for a, b in [(b"min_count=3750000", b"min_count=3700000"), (b"deferred=1", b"deferred=2"),
                     (b"last_band=-1", b"last_band=0"), (b"eligible_band=27", b"eligible_band=26"),
                     (b"release_band=28", b"release_band=27"), (b"idle_ticks=0", b"idle_ticks=1"),
                     (b"early0,on=1", b"early0,on=0"), (b"tail_ack=2448", b"tail_ack=0")]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                runner.logs.verify("sd-tail-release", raw.replace(a, b, 1))

    def test_bridge_uses_preconsume_head_and_carries_exactly_once(self):
        raw = duo_fixture(bridge=True, bridge_head=12)
        result = self.invoke("sd-bridge", output=raw)["result"]
        self.invoke("idle", output=IDLE, start="sd-bridge", after=self.out / "capture.json")
        self.assertTrue(result["trace_usable"])
        self.assertEqual([c["bridge"]["hit"] for c in result["cases"]], [0, 1, 1, 0])
        for c in result["cases"]:
            self.assertEqual(len(c["transfers"]), 74)
            self.assertEqual(28 in c["launch_ids"], bool(c["bridge"]["hit"]))
            self.assertEqual(c["b_first_ready"], c["transfers"][37]["end"])
            self.assertLess(c["a_end"], c["b_first_ready"])
        miss = runner.logs.verify("sd-bridge", duo_fixture(bridge=True, bridge_head=11))
        self.assertTrue(all(28 not in c["launch_ids"] for c in miss["cases"]))
        for a, b in [(b"a_acked=2448", b"a_acked=2447"), (b"b_bytes=52224", b"b_bytes=0"),
                     (b"hit=1,head=12", b"hit=0,head=11"), (b"from=27,to=28", b"from=26,to=28"),
                     (b"bridge1,on=1", b"bridge1,on=0"), (b"ram1=0xa0416000", b"ram1=0xa01b0000"),
                     (b"cross_bundle=bridge", b"cross_bundle=0")]:
            self.assertIn(a, raw)
            with self.subTest(a=a), self.assertRaises(ValueError):
                runner.logs.verify("sd-bridge", raw.replace(a, b, 1))

    def test_cold_chain_and_pair_barrier(self):
        raw = duo_fixture(chain=True)
        data = self.invoke("sd-chain", output=raw)["result"]
        self.invoke("idle", output=IDLE, start="sd-chain", after=self.out / "capture.json")
        for c in data["cases"]:
            self.assertEqual(len(c["transfers"]), 148)
            self.assertEqual(len(c["observed_ticks"]), 44)
            self.assertFalse({28, 56, 84}.intersection(c["launch_ids"]))
            self.assertEqual(c["publications"][3]["jobs"], 11 if c["arm"] == "pair" else 6)
            self.assertLess(c["c_pub"], c["c_first_ready"])
            self.assertEqual(c["c_pub"] < c["b_end"], c["arm"] == "chain")
        for old, new in ((b"first=22,jobs=11", b"first=22,jobs=6"),
                         (b"first=22,jobs=6,band=41", b"first=22,jobs=6,band=40"),
                         (b"ack=1428", b"ack=1381"), (b"ack=2448", b"ack=2447"),
                         (b"ordinal=2,source=a", b"ordinal=2,source=b"),
                         (b"bundle=d,lba=11440", b"bundle=d,lba=8992"),
                         (b"ram=0xa02e3000", b"ram=0xa01b0000"),
                         (b"repeat_bad=0", b"repeat_bad=1")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("sd-chain", raw.replace(old, new, 1))

    def test_chain_reuses_two_guarded_destinations(self):
        raw = duo_fixture(slots=True)
        result = runner.logs.verify("sd-chain-slots", raw)
        self.assertEqual(result["summary"]["slots"]["payload_bytes"], 104448)
        self.assertEqual(result["summary"]["full"]["payload_bytes"], 5013504)
        for i in (1, 2):
            case = result["cases"][i]
            self.assertEqual(len(case["transfers"]), 148)
            self.assertEqual([r["ram"] for r in case["consumer_spans"]], [0xa01b0000, 0xa01be000]*56)
        for old, new in ((b"index=1,ram=0xa01be000", b"index=1,ram=0xa01b0000"),
                         (b"slots1,kind=rsp,band=3,part=0,ram=0xa01be000", b"slots1,kind=rsp,band=3,part=0,ram=0xa01b0000"),
                         (b"slots2,kind=pi,band=2,part=1,ram=0xa01b6800", b"slots2,kind=pi,band=2,part=1,ram=0xa01b0000"),
                         (b"tail_band=98", b"tail_band=96"), (b"tail_bad=0", b"tail_bad=1"),
                         (b"retained_bad=0", b"retained_bad=1")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("sd-chain-slots", raw.replace(old, new, 1))

    def test_chain_lengths_price_only_present_experts(self):
        raw = duo_fixture(length=True)
        result = runner.logs.verify("sd-chain-length", raw)
        self.assertEqual([c["experts"] for c in result["cases"]], [1, 2, 3, 4, 4, 3, 2, 1])
        for c in result["cases"]:
            count = c["experts"]
            self.assertEqual(len(c["publications"]), 2*count-1)
            self.assertEqual(len(c["observed_ticks"]), 11*count)
            self.assertEqual(len(c["transfers"]), 37*count)
            self.assertEqual(len(c["consumer_spans"]), 28*count)
            self.assertEqual("b_first_ready" in c, count > 1)
            self.assertEqual(c["buffers"]["retained"][0]["band"], 28*count-2)
        s = result["summary"]
        self.assertEqual(s["len3"]["saved_vs_separate"],
                         s["len2"]["total_count"]+s["len1"]["total_count"]-s["len3"]["total_count"])
        for old, new in ((b"experts=1,jobs=11", b"experts=2,jobs=11"),
                         (b"band=26,tail_band=14", b"band=110,tail_band=98"),
                         (b"band=82,tail_band=70", b"band=82,tail_band=98"),
                         (b"mode=slots,count=2", b"mode=full,count=2"),
                         (b"CHAIN_EXPERT,case=len3_2,ordinal=2,source=a",
                          b"CHAIN_EXPERT,case=len3_2,ordinal=2,source=b")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("sd-chain-length", raw.replace(old, new, 1))

    def test_hot_slot_has_no_cold_fence_or_retirement_credit(self):
        raw = duo_fixture(hot=True)
        data = runner.logs.verify("sd-chain-hot", raw)
        for i, c in enumerate(data["cases"]):
            self.assertEqual(c["sources"], list("baba"))
            self.assertEqual(len(c["observed_ticks"]), 33)
            self.assertEqual(c["hot_heads"], 11 if i in (1, 2) else 0)
            self.assertEqual([p["jobs"] for p in c["publications"]], [11, 6, 5, 6, 5])
            self.assertEqual(c["publications"][1]["band"], 41)
            self.assertEqual(c["sp"]["early"], 2192)
        for old, new in ((b"offset=37748736,", b"offset=33554432,"),
                         (b"phase=after", b"phase=before"), (b"mode=early,hot_start", b"mode=serial,hot_start"),
                         (b"hot_pi=37", b"hot_pi=36"), (b"post_band=28", b"post_band=0"),
                         (b"band=41,head=11,ack=1428", b"band=41,head=11,ack=2448"),
                         (b"post_lo=", b"post_lo=1"), (b"cold_start=", b"cold_start=1")):
            self.assertIn(old, raw)
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-chain-hot", raw.replace(old, new, 1))

    def test_chain_tile_keeps_pi_policy_and_one_drain_per_band(self):
        raw = duo_fixture(tile=True)
        data = runner.logs.verify("sd-chain-tile", raw)
        self.assertEqual([c["sp"]["early"] for c in data["cases"]], [0, 2192, 2192, 0])
        self.assertEqual(data["summary"]["tile"]["saved_vs_serial"], 0)
        self.assertEqual(data["summary"]["serial"]["look_count"], data["summary"]["tile"]["look_count"])
        for old, new in ((b"scratch=1", b"scratch=2"), (b"early=2192", b"early=2303"),
                         (b"early=0", b"early=2192"), (b"launches=2304", b"launches=2305"),
                         (b"reads=2304", b"reads=2303"), (b"drains=112", b"drains=896"),
                         (b"fills=112", b"fills=111"), (b"look=1", b"look=0"),
                         (b"mode=serial", b"mode=tile"), (b"mode=slots", b"mode=full")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("sd-chain-tile", raw.replace(old, new, 1))

    def test_chain_fallback_checks_all_four_experts_per_arm(self):
        import q8_sd_duo as duo
        import q8_sd_log as sd
        for fixture, plans in (("sd-chain", [duo.CHAIN_PLAN]),
                               ("sd-chain-watch", duo.CHAIN_WATCH_PLANS),
                               ("sd-chain-slots", duo.CHAIN_SLOTS_PLANS),
                               ("sd-chain-length", duo.CHAIN_LENGTH_PLANS),
                               ("sd-chain-tile", duo.CHAIN_TILE_PLANS),
                               ("sd-chain-tile-watch", duo.CHAIN_TILE_WATCH_PLANS),
                               ("sd-chain-hot", duo.CHAIN_HOT_PLANS),
                               ("sd-chain-partition", duo.PARTITION_PLANS),
                               ("sd-chain-phase", duo.PHASE_PLANS),
                               ("sd-chain-balance", duo.BALANCE_PLANS),
                               ("sd-chain-resident", duo.RESIDENT_PLANS),
                               ("sd-chain-prefix", duo.PREFIX_PLANS),
                               ("sd-chain-resident-watch", duo.RESIDENT_WATCH_PLANS),
                               ("sd-chain-all-hot", duo.ALL_HOT_PLANS),
                               ("sd-chain-probe", duo.CHAIN_PROBE_PLANS)):
            rows = [sd.BOOT, sd.EXTENT_PLAN, "SDOV,WINDOW,offset=4896,sectors=2448", *plans,
                    "SDOV,UNSUPPORTED,reason=sc64_signature", *([sd.RSP_RAW]*3), sd.CACHE_SMOKE,
                    "SDOV,LOOK_SMOKE,experts=8,repeat_winners=112,repeat_bad=0,errors=0",
                    "SDOV,GATE_SMOKE,experts=8,pairs=4096,codes=4096,scales=128,logits=14336,edge_bad=0,errors=0",
                    sd.RSP_SMOKE, sd.FALLBACK]
            if fixture in ("sd-chain-resident", "sd-chain-prefix", "sd-chain-all-hot", "sd-chain-resident-watch"):
                gated = rows[-4:-2]
                rows[-4:-2] = [
                    *gated, "SDOV,CHAIN_TILE_SMOKE,mode=tile,launches=4608,reads=4608,early=4384,fills=224,drains=224,errors=0",
                    *gated, "SDOV,CHAIN_TILE_SMOKE,mode=resident,launches=4608,reads=4608,early=4384,fills=224,drains=224,errors=0"]
            elif fixture in ("sd-chain-tile", "sd-chain-tile-watch", "sd-chain-probe", "sd-chain-hot",
                           "sd-chain-partition", "sd-chain-phase", "sd-chain-balance"):
                gated = rows[-4:-2]
                rows[-4:-2] = [
                    sd.RSP_RAW, *gated,
                    "SDOV,CHAIN_TILE_SMOKE,mode=serial,launches=4608,reads=4608,early=0,fills=224,drains=224,errors=0",
                    sd.RSP_RAW, *gated,
                    "SDOV,CHAIN_TILE_SMOKE,mode=tile,launches=4608,reads=4608,early=4384,fills=224,drains=224,errors=0"]
                if fixture == "sd-chain-probe":
                    rows.insert(-3, "SDOV,CHAIN_PROBE_SMOKE,mode=tile,gate=128,down=96,errors=0")
                    rows.insert(-8, "SDOV,CHAIN_PROBE_SMOKE,mode=serial,gate=0,down=0,errors=0")
            raw = ("\n".join(rows)+"\n").encode()
            self.assertFalse(runner.logs.verify(fixture, raw)["timing_usable"])
            with self.assertRaises(ValueError):
                runner.logs.verify(fixture, raw.replace(b"repeat_winners=112", b"repeat_winners=56"))

    def test_chain_partition_changes_fences_and_ack_thresholds(self):
        raw = duo_fixture(partition=True)
        data = runner.logs.verify("sd-chain-partition", raw)
        self.assertTrue(data["trace_usable"])
        for c, n in zip(data["cases"], (11, 10, 10, 10, 10, 11), strict=True):
            self.assertEqual(len(c["trace"]["jobs"]), 4*n)
            self.assertEqual([p["jobs"] for p in c["publications"]], [n]+[6, n-6]*3)
            self.assertEqual(c["publications"][1]["band"], 14 if c["arm"] == "aligned" else 13)
            self.assertEqual(c["trace"]["jobs"][-1]["ordinal"], 3)
            self.assertEqual(sum(j["sectors"] for j in c["trace"]["jobs"]), 4*2448)
        for old, new in ((b"kind=compact,job=10", b"kind=aligned,job=10"),
                         (b"kind=aligned,jobs=10", b"kind=compact,jobs=10"),
                         (b"prefix_sectors=1479", b"prefix_sectors=1424"),
                         (b"band=14,head=10,ack=1530", b"band=13,head=10,ack=1428"),
                         (b"jobs=4,band=27", b"jobs=5,band=27"),
                         (b"on=1,band=0", b"on=0,band=0")):
            self.assertIn(old, raw)
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-chain-partition", raw.replace(old, new, 1))

    def test_split_intervals_separate_dat_and_both_gaps(self):
        raw = restart_fixture(split=True)
        result = runner.logs.verify("sd-phase-split", raw)
        self.assertTrue(result["trace_usable"])
        self.assertEqual(sum(c["jobs"] for c in result["cases"]), 512)
        for c in result["cases"]:
            self.assertEqual(len(c["groups"]), 8)
            self.assertEqual(c["center_dat_gap_ns"], c["center_inner_gap_ns"] + c["center_outer_gap_ns"])
            for i, g in enumerate(c["groups"]):
                self.assertEqual(g["dat_ns"], g["first_dat_ns"]+g["second_dat_ns"])
                self.assertEqual(g["second_sector"], c["k"]+256*i+c["cut"] if c["cut"] else None)
                self.assertEqual(g["jobs"], 2 if c["cut"] else 1)
        self.assertGreater(result["summary"]["a160_96"]["dat_per_restart"], 0)
        for old, new in ((b"k=144,cut=112", b"k=144,cut=96"),
                         (b"cut=96,tail=240,jobs=18", b"cut=96,tail=240,jobs=10"),
                         (b"arm=14,k=160", b"arm=13,k=160")):
            self.assertIn(old, raw)
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-phase-split", raw.replace(old, new, 1))

    def test_chain_distinct_validates_adjacent_reuse_and_ordinal_labels(self):
        raw = duo_fixture(distinct=True)
        data = runner.logs.verify("sd-chain-distinct", raw)
        self.assertTrue(data["trace_usable"])
        self.assertEqual([f["bundle"] for f in data["files"]], list("cdef"))
        self.assertEqual(list(data["oracle"]), ["cd", "de", "ef"])
        for j, key in enumerate(data["oracle"], 1):
            for table in data["oracle"][key].values():
                self.assertEqual([p["job"] for p in table], list(range(10*j, 10*j+10)))
        for case, k in zip(data["cases"], (144, 160, 160, 144), strict=True):
            self.assertEqual(case["sources"], list("cdef"))
            self.assertEqual(case["sectors_per_descriptor"][0], k)
            self.assertEqual(len(case["trace"]["jobs"]), 40)
        for old, new in ((b"from_lba=27000", b"from_lba=27001"),
                         (b"to_lba=33000", b"to_lba=24000"),
                         (b"from=e,to=f,kind=k160,job=30", b"from=e,to=f,kind=k160,job=20"),
                         (b"equal=2,different=142", b"equal=144,different=0"),
                         (b"equal=2,different=142", b"equal=1,different=143"),
                         (b"bundle=c,source_lba=24001", b"bundle=a,source_lba=24001"),
                         (b"ordinal=3,source=f", b"ordinal=3,source=d")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("sd-chain-distinct", raw.replace(old, new, 1))

    def test_chain_distinct_identical_descriptor_ends_before_timing(self):
        prefix = duo_fixture(distinct=True).split(b"SDOV,FILE,")[0]
        raw = prefix.replace(b"whole=0", b"whole=1", 1) + (
            b"SDOV,SLICE_UNSUPPORTED,reason=identical_descriptor,jobs=1\n"
            b"SDOV,UNSUPPORTED,reason=identical_descriptor\nSDOV,END,mode=fallback,cases=0,errors=0\n")
        data = runner.logs.verify("sd-chain-distinct", raw)
        self.assertFalse(data["timing_usable"])
        with self.assertRaises(ValueError):
            runner.logs.verify("sd-chain-distinct", raw.replace(b"jobs=1\n", b"jobs=2\n"))

    def test_chain_phase_fixed_interior_and_variable_ownership(self):
        raw = duo_fixture(phase_cuts=True)
        data = runner.logs.verify("sd-chain-phase", raw)
        self.assertTrue(data["trace_usable"])
        for c, k in zip(data["cases"], (144, 160, 176, 204, 204, 176, 160, 144), strict=True):
            self.assertEqual(c["arm"], f"k{k}")
            self.assertEqual([j["sectors"] for j in c["trace"]["jobs"]], ([k]+[256]*8+[400-k])*4)
            self.assertEqual([p["jobs"] for p in c["publications"]], [10, 6, 4, 6, 4, 6, 4])
            self.assertEqual(c["publications"][1]["band"], 13 if k == 144 else 14)
        for old, new in ((b"k=204,tail=196", b"k=204,tail=204"),
                         (b"kind=k160,job=10", b"kind=k144,job=10"),
                         (b"prefix_sectors=1484", b"prefix_sectors=1479"),
                         (b"band=14,head=10,ack=1530", b"band=13,head=10,ack=1428"),
                         (b"on=1,band=0", b"on=0,band=0")):
            self.assertIn(old, raw)
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-chain-phase", raw.replace(old, new, 1))

    def test_unrecorded_geometry_rotates_and_retires_in_the_correct_window(self):
        raw = duo_fixture(balance=True)
        result = runner.logs.verify("sd-chain-balance", raw)
        self.assertEqual(len(result["cases"]), 18)
        self.assertEqual(len(result["blocks"]), 3)
        for arm in ("hybrid", "k144", "k160"):
            group = [c for c in result["cases"] if c["arm"] == arm]
            self.assertEqual(sorted(c["position"] for c in group), list(range(6)))
            self.assertEqual([len(c["observed_ticks"]) for c in group], [44 if arm == "hybrid" else 40]*6)
            self.assertFalse(any("trace" in c for c in group))
        for old, new in ((b"case=h16,kind=hybrid", b"case=h16,kind=k160"),
                         (b"block=1,parts=144", b"block=0,parts=144"),
                         (b"parts=160+8x256+240", b"parts=144+8x256+256"),
                         (b"band=14,head=10,ack=1530", b"band=13,head=10,ack=1428"),
                         (b"cases=18,errors=0", b"cases=8,errors=0")):
            self.assertIn(old, raw)
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-chain-balance", raw.replace(old, new, 1))

    def test_resident_chain_watch_pairs_and_raw_schedule(self):
        raw = duo_fixture(resident=True, watch=True)
        result = runner.logs.verify("sd-chain-resident-watch", raw)
        self.assertTrue(result["trace_usable"])
        self.assertEqual([len(pair["jobs"]) for pair in result["contrasts"]], [40, 40])
        self.assertEqual([c["case"] for c in result["cases"] if c["watch"]["on"]],
                         ["resident1", "tile3", "tile4", "resident6"])
        self.assertEqual(result["recorder_effect"]["interaction"], {"wall": 0, "head": 0})
        for arm in result["summary"].values():
            self.assertEqual(arm["off_total_count"], arm["on_total_count"])
        for old, new in ((b"on=1,band=0", b"on=0,band=0"),
                         (b"case=resident6,ordinal=0,kind=base", b"case=tile4,ordinal=0,kind=base"),
                         (b"control=0x0b\nTE", b"control=0x09\nTE")):
            self.assertIn(old, raw)
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-chain-resident-watch", raw.replace(old, new, 1))

    def test_all_hot_cart_ranges_and_untimed_guard_checks(self):
        raw = duo_fixture(all_hot=True)
        result = runner.logs.verify("sd-chain-all-hot", raw)
        for c in result["cases"]:
            self.assertEqual((c["polls"], c["look_count"], len(c["transfers"])), (0, 108, 148))
            self.assertFalse(c["publications"])
            self.assertEqual(sum(p["elapsed"] for p in c["hot_prefixes"]), c["total_count"])
            self.assertEqual(c["prefix_4"], c["total_count"])
            self.assertEqual(c["transfers"][37]["offset"], 0x02140000)
        self.assertEqual(result["summary"]["resident"]["saved_vs_tile"], 0)
        for old, new in ((b"cart_guard_bad=0", b"cart_guard_bad=1"),
                         (b"phase=after,ordinal=3", b"phase=after,ordinal=2"),
                         (b"kind=expert,index=28,part=0,offset=1310720", b"kind=expert,index=28,part=0,offset=0"),
                         (b"to=29,offset=1362944", b"to=29,offset=52224"),
                         (b"CHAIN_HOT_END,case=tile0,ordinal=1", b"CHAIN_HOT_END,case=tile0,ordinal=2"),
                         (b"SDOV,CHAIN_TILE,case=tile3", b"SDOV,PUB,case=tile3")):
            self.assertIn(old, raw)
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-chain-all-hot", raw.replace(old, new, 1))

    def test_resident_chain_preloads_are_nested_and_kernel_is_external(self):
        raw = duo_fixture(resident=True)
        result = runner.logs.verify("sd-chain-resident", raw)
        cases = result["cases"]
        self.assertEqual([len(c["preloads"]) for c in cases], [0, 8, 8, 0])
        self.assertEqual([c["arm"] for c in cases], ["tile", "resident", "resident", "tile"])
        self.assertEqual(result["summary"]["resident"]["base_count"], 40)
        self.assertEqual(result["summary"]["resident"]["down_count"], 28)
        self.assertEqual(result["summary"]["resident"]["saved_vs_tile"], 0)
        for c in cases:
            self.assertEqual(c["with_kernel"], c["total_count"] + 40)
            self.assertEqual(len(c["observed_ticks"]), 40)
        base, down = [s for s in raw.splitlines() if s.startswith(b"SDOV,CHAIN_ACT,")][:2]
        for old, new in ((b"case=tile0,mode=tile,lo=", b"case=tile0,mode=resident,lo="),
                         (b"total=40\nSDOV,CHAIN_TILE", b"total=39\nSDOV,CHAIN_TILE"),
                         (base, base.replace(b"1536", b"1024")),
                         (down, down.replace(b"ordinal=0", b"ordinal=1")),
                         (base, base.split(b",lo=")[0] + b",lo=0,hi=1,bytes=1536"),
                         (down+b"\n", b"")):
            self.assertIn(old, raw)
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-chain-resident", raw.replace(old, new, 1))

    def test_joined_prefetch_keeps_global_ring_and_disjoint_page_owners(self):
        raw = duo_fixture(handoff=True)
        cases = runner.logs.verify("sd-handoff", raw)["cases"]
        self.assertEqual([c["routed_bytes"] for c in cases], [0,0,524288,524288,0,0])
        self.assertEqual([c["poll_spans"][-1]["head"] for c in cases], [40,48,44,44,48,40])
        self.assertEqual([x["first"] for x in cases[2]["publications"]], [8,16,20,24,30,34,40])
        for a,b in ((b"status=0x80080008", b"status=0x80088008"),
                    (b"ready_head=8", b"ready_head=7"),
                    (b"first=8,jobs=8,band=0,head=8,ack=512", b"first=8,jobs=8,band=0,head=8,ack=0"),
                    (b"slot=2,logical=131072", b"slot=1,logical=131072"),
                    (b"expect=file,bad=0", b"expect=file,bad=1"),
                    (b"total_jobs=44", b"total_jobs=36"),
                    (b"scratch=0x02d20000", b"scratch=0x02000000")):
            with self.subTest(a=a):
                self.assertIn(a,raw)
                with self.assertRaises(ValueError):
                    runner.logs.verify("sd-handoff", raw.replace(a,b,1))

    def test_longer_piece_moves_first_only_inside_ready_band(self):
        raw = duo_fixture(long_first=True)
        cases = runner.logs.verify("sd-long", raw)["cases"]
        for c in cases:
            high = [p for p in c["transfers"] if "nested_band" in p and p["part"]]
            self.assertEqual(len(high), 20 if c["case"].startswith("l") else 0)
            for p in high:
                low, = [q for q in c["transfers"] if q["index"] == p["index"] and not q["part"]]
                self.assertLessEqual(p["end"], low["start"])
                self.assertGreater(p["bytes"], low["bytes"])
                self.assertEqual(p["ram"], low["ram"]+low["bytes"])
        for old, new in [(b"index=5,part=1", b"index=5,part=0"),
                         (b"kind=pi,band=5,part=1",b"kind=pi,band=5,part=0"),
                         (b"l33_1,bg=0,kind=expert,index=5,part=1",b"l33_1,bg=0,kind=expert,index=5,part=0")]:
            self.assertIn(old, raw)
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-long", raw.replace(old,new,1))

    def test_range_release_keeps_joined_ack_with_shorter_head(self):
        raw = duo_fixture(range_release=True)
        cases = runner.logs.verify("sd-range",raw)["cases"]
        self.assertEqual(len(cases),12)
        for case in cases:
            a, b = int(case["case"][1]), int(case["case"][2])
            self.assertEqual(case["handoff"]["choice"]["ranks"], 12 if b == 2 else 14)
            self.assertEqual(case["publications"][1]["ack_sectors"], 1428)
            early = case["case"].startswith("r")
            self.assertEqual(case["publications"][1]["head"], 18-a-2*early)
        for old, new in [(b"r=6-d,", b"r=5-d,"), (b"code=425,ranks=12", b"code=425,ranks=14"),
                         (b"head=12,ack=1428",b"head=12,ack=1423"),
                         (b"head=12,ack=1428",b"head=9,ack=1428")]:
            self.assertIn(old,raw)
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-range", raw.replace(old,new,1))

    def test_table_mirror_distinguishes_permanent_b0_from_d0(self):
        raw = duo_fixture(table=True)
        result = runner.logs.verify("sd-table",raw)
        self.assertEqual(len(result["cases"]),12)
        for case in result["cases"]:
            name = case["case"]
            early = case["handoff"]
            n = 9 if name[1:5] == "3222" else 8
            self.assertEqual(early["choice"]["ranks"], 8 if name[0] == "a" else 14)
            self.assertEqual(early["timing"]["end_head"], 48-n)
            self.assertEqual({x["slot"] for x in early["routes"]},set(range(n)))
            self.assertEqual(sum(x["bytes"] for x in early["routes"] if x["slot"] == 8), (n-8)*131072)
            self.assertEqual(case["routed_bytes"],n*131072)
        for old, new in [(b"code=437,ranks=8",b"code=437,ranks=14"),
                         (b"code=460,ranks=14",b"code=450,ranks=14"),
                         (b"slot=3,owner=D0",b"slot=3,owner=B0"),
                         (b"guard_hi=0,ok=1", b"guard_hi=1,ok=1"),
                         (b"slot=8,logical=0", b"slot=3,logical=0"),
                         (f"index=28,part=0,offset={0x2e60000},".encode(),
                          f"index=28,part=0,offset={0x3760000},".encode()),
                         (b"head=13,ack=1428",b"head=13,ack=1423")]:
            self.assertIn(old,raw)
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-table", raw.replace(old,new,1))

    def test_choice_uses_routed_depths_and_actual_rank_order(self):
        raw = duo_fixture(choice=True)
        cases = runner.logs.verify("sd-choice",raw)["cases"]
        self.assertEqual(len(cases), 12)
        for case in cases:
            selected = case["handoff"]["choice"]
            self.assertEqual(selected["hi"]-selected["lo"], 1)
            high = [p["index"]//28 for p in case["transfers"] if "nested_band" in p and p["part"]]
            expected = {"b": [], "r": [3]*5, "t": [1]*5+[2]*5+[3]*5}
            self.assertEqual(high, expected[case["case"][0]])
        for old, new in [(b"code=450,ranks=14",b"code=575,ranks=14"),
                         (b"code=575,ranks=8",b"code=575,ranks=14"),
                         (b"ranks=14,lo=",b"ranks=14,lo=1"),
                         (b"mask=63\n",b"mask=127\n"),
                         (b"t33_2,kind=pi,band=33,part=1",b"t33_2,kind=pi,band=33,part=0")]:
            self.assertIn(old,raw)
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-choice",raw.replace(old,new,1))

    def test_deep_prefixes_use_joined_ack_and_all_short_jobs(self):
        raw = duo_fixture(depth_sweep=True)
        cases = runner.logs.verify("sd-depth",raw)["cases"]
        counts = [44,43,42,41,42,43]
        self.assertEqual([c["handoff"]["timing"]["end_head"] for c in cases],counts+counts[::-1])
        self.assertEqual([p["jobs"] for p in cases[3]["publications"]],[6,3,4,6,4,6,4])
        self.assertEqual({r["slot"] for r in cases[3]["handoff"]["routes"]},set(range(7)))
        self.assertEqual(cases[2]["arm"],"d42")
        for old,new in ((b"slot=6,logical=393216",b"slot=6,logical=262144"),
                        (b"first=14,jobs=3",b"first=14,jobs=4"),
                        (b"file_sector=5408",b"file_sector=7600"),
                        (b"slot=6,logical=393216",b"slot=7,logical=393216")):
            self.assertIn(old,raw)
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-depth",raw.replace(old,new,1))

    def test_same_early_slate_different_consumer_ranks(self):
        raw = duo_fixture(rank=True)
        cases = runner.logs.verify("sd-rank", raw)["cases"]
        self.assertEqual([c["poll_spans"][-1]["head"] for c in cases],
                         [48,46,46,46,44,44,46,46,46,48])
        for i, pages in enumerate((set(), {0,2}, {0,1}, {1,3}, {0,1,2,3})):
            for c in (cases[i], cases[9-i]):
                self.assertEqual({r["slot"] for r in c["handoff"]["routes"]}, pages)
                self.assertEqual(c["routed_bytes"], 131072*len(pages))
        for old, wrong in ((b"used=0/5/3", b"used=0/3/5"), (b"total_jobs=46",b"total_jobs=44"),
                           (b"slot=3,logical=131072",b"slot=2,logical=131072")):
            self.assertIn(old,raw)
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-rank",raw.replace(old,wrong,1))

    def test_rank_watch_follows_both_sides_of_handoff(self):
        raw = duo_fixture(rank=True,watch=True)
        def verify(stream):
            return runner.logs.verify("sd-rank-watch",stream)
        result = verify(raw)
        self.assertTrue(result["trace_usable"])
        self.assertEqual(len(result["cases"]),20)
        for i,c in enumerate(result["cases"]):
            self.assertEqual(c["watch"]["on"],(i%2)^(i//10))
            if c["watch"]["on"]:
                jobs = c["trace"]["jobs"]
                self.assertEqual(len(jobs),48-c["routed_bytes"]//131072)
                self.assertLess(jobs[7]["observed_count"],c["early_count"])
                self.assertGreater(jobs[8]["observed_count"],c["early_count"])
                self.assertEqual(c["trace"]["origin_count"],c["handoff"]["origin_count"])
        for a,b in ((b"record=0101010101",b"record=1101010101"),
                    (b"case=stack1,on=1",b"case=stack1,on=0"),
                    (b"control=0x0b",b"control=0x09")):
            self.assertIn(a,raw)
            with self.assertRaises(ValueError):
                verify(raw.replace(a,b,1))
        # A merged DMA/DAT pulse is not a complete set of jobs.
        self.assertFalse(verify(raw.replace(b"5:0:3",b"5:0:1",1))["trace_usable"])

    def test_prefix_preserves_global_head_and_parity_across_a_page_split(self):
        raw = duo_fixture(prefix=True)
        result = runner.logs.verify("sd-chain-prefix", raw)
        self.assertEqual([c["pinned_bytes"] for c in result["cases"]], [0, 131072, 131072, 0])
        cold, pin, other, _ = result["cases"]
        self.assertEqual([len(c["observed_ticks"]) for c in result["cases"]], [40, 39, 39, 40])
        for c in (pin, other):
            self.assertEqual([p["first"] for p in c["publications"]], [0, 9, 15, 19, 25, 29, 35])
            self.assertEqual(c["b_first_head"], c["observed_ticks"][9])
            self.assertLess(c["first_ready"], c["first_head"])
            self.assertEqual([p["offset"] for p in c["transfers"][:4]],
                             [0x02200000, 0x0220cc00, 0x02219800, 0x02020000])
            self.assertEqual(c["transfers"][74]["offset"], 0x02000000)
            self.assertEqual(len(c["preloads"]), 8)
            self.assertEqual([(p["ram"], p["bytes"]) for p in c["transfers"]],
                             [(p["ram"], p["bytes"]) for p in cold["transfers"]])
        # Job zero must be complete before even the resident fragment of
        # band 2 can be carried. This is a valid empty poll on its own.
        first = next(line for line in raw.splitlines() if
                     line.startswith(b"SDOV,HEAD,case=pin1,bg=0,first=0,jobs=1,"))
        empty = first.replace(b"jobs=1", b"jobs=0").replace(b"head=1", b"head=0").replace(
            b"0x80010009", b"0x80000009")
        with self.assertRaisesRegex(ValueError, "expected SDOV HEAD"):
            runner.logs.verify("sd-chain-prefix", raw.replace(first, empty, 1))
        for old, new in ((b"pin1,phase=after,ordinal=0", b"pin1,phase=after,ordinal=2"),
                         (b"pin2,mode=resident", b"pin2,mode=tile"),
                         (b"index=0,part=0,offset=35651584", b"index=0,part=0,offset=33554432"),
                         (b"index=56,part=0,offset=33554432", b"index=56,part=0,offset=35651584"),
                         (b"pin1,bg=0,first=9,jobs=6", b"pin1,bg=0,first=10,jobs=6")):
            self.assertIn(old, raw)
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-chain-prefix", raw.replace(old, new, 1))

    def test_chain_probe_matches_nested_head_launch_and_fallback(self):
        raw = duo_fixture(probes=True)
        data = runner.logs.verify("sd-chain-probe", raw)
        cases = data["cases"]
        self.assertEqual([c["probe_ids"] for c in cases], [[], [90], [90, 103], [90], [], []])
        self.assertEqual([c["nested_poll_count"] for c in cases], [0, 2, 4, 4, 0, 0])
        self.assertEqual(data["summary"]["one"]["probes_busy"], 1)
        self.assertEqual(data["summary"]["all"]["probes_miss"], 1)
        for c in cases:
            self.assertEqual(c["total_count"], c["consumer_count"]+c["exposed_pi_count"]+
                             c["gate_count"]+c["issue_count"]+c["observe_count"]-
                             c["nested_poll_count"]+c["unmarked_count"])
        for old, new in ((b"from=89,to=90,tile=12", b"from=89,to=90,tile=11"),
                         (b"tile=6,required=42", b"tile=6,required=41"),
                         (b"status=1,result=busy", b"status=0,result=busy"),
                         (b"status=0,result=hit", b"status=4,result=hit"),
                         (b"result=hit,lo=", b"result=miss,lo="),
                         (b"result=off,lo=", b"result=off,lo=999"),
                         (b"head_lo=0,head_hi=0", b"head_lo=1,head_hi=0"),
                         (b"head_hi=0,launch_lo=0", b"head_hi=0,launch_lo=1"),
                         (b"CHAIN_PROBE,case=one1", b"CHAIN_PROBE,case=all2")):
            self.assertIn(old, raw)
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-chain-probe", raw.replace(old, new, 1))

    def test_chain_tile_watch_pairs_the_recorded_cases(self):
        import q8_sd_frontier
        raw = duo_fixture(tile=True, watch=True)
        data = runner.logs.verify("sd-chain-tile-watch", raw)
        self.assertTrue(data["trace_usable"])
        self.assertEqual([len(p["jobs"]) for p in data["contrasts"]], [44, 44])
        self.assertEqual([c["sp"]["early"] for c in data["cases"]], [0, 2192, 2192, 0]*2)
        self.assertEqual([c["watch"]["on"] for c in data["cases"]], [0, 1, 0, 1, 1, 0, 1, 0])
        opportunities = q8_sd_frontier.analyze(data)
        self.assertEqual(set(opportunities["misses"]), {"tile1", "serial3", "serial4", "tile6"})
        for c in (c for c in data["cases"] if c["watch"]["on"]):
            rows = opportunities["misses"][c["case"]]
            self.assertEqual(len(rows) + len(c["launch_ids"]), 4*27)
            for r in rows:
                self.assertNotEqual(r["incoming"] % 28, 0)
                self.assertLess(r["head"], r["required"])
                self.assertLessEqual(r["local_ceiling"], min(r["span"]+1, r["synchronous_count"]))
        with self.assertRaises(ValueError):
            q8_sd_frontier.analyze(dict(data, trace_usable=False))
        for old, new in ((b"early=2192", b"early=2193"), (b"on=1,band=0", b"on=0,band=0"),
                         (b"control=0x0b\nTE", b"control=0x09\nTE"), (b"tile6,mode=tile", b"tile6,mode=serial")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("sd-chain-tile-watch", raw.replace(old, new, 1))

    def test_chain_watch_with_coincident_clock_bins(self):
        raw = duo_fixture(chain=True, watch=True)
        decoded = runner.logs.verify("sd-chain-watch", raw)
        self.assertTrue(decoded["trace_usable"])
        self.assertEqual([len(p["jobs"]) for p in decoded["contrasts"]], [44, 44])
        self.assertEqual(decoded["recorder_effect"]["interaction"]["wall"], 0)
        for case in decoded["cases"]:
            if not case["watch"]["on"]:
                self.assertNotIn("trace", case)
                continue
            self.assertEqual(case["trace"]["tick_ns"], 320)
            self.assertGreaterEqual(case["d11_raw_hi"]-case["d11_raw_lo"], 30)
            self.assertGreater(case["b11_c1_ns"], 0)
        for old, new in ((b"control=0x0b\nTE", b"control=0x09\nTE"),
                         (b"head=0,sent=0,pi_status=0", b"head=0,sent=0,pi_status=2"),
                         (b"band=0,head=0,sent=0", b"band=0,head=0,sent=6"),
                         (b"arm_lo=4294966896", b"arm_lo=400")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("sd-chain-watch", raw.replace(old, new, 1))

    def test_mid_read_hit_late_busy_or_already_ready(self):
        for mode in ("hit", "late", "busy", "ordinary"):
            with self.subTest(mode=mode):
                data = runner.logs.verify("sd-mid", duo_fixture(mid=mode))
                self.assertTrue(data["trace_usable"])
                for case in data["cases"]:
                    m = case["mid"]
                    self.assertEqual(m["candidate"], mode != "ordinary")
                    self.assertEqual(m["polled"], m["enabled"] and mode in ("hit", "late"))
                    self.assertEqual(m["launched"], m["enabled"] and mode == "hit")
                    self.assertEqual(34 in case["launch_ids"], m["launched"] or mode == "ordinary")
                    self.assertEqual(case["nested_poll_count"], 2*m["polled"])
                    self.assertEqual(case["total_count"], case["issue_count"]+case["observe_count"]
                                     -case["nested_poll_count"]+case["consumer_count"]+case["gate_count"]
                                     +case["exposed_pi_count"]+case["unmarked_count"])

    def test_mid_rejects_false_launch_and_bad_timestamps(self):
        raw = duo_fixture(mid="hit")
        for a, b in [(b"pi_status=0", b"pi_status=4"), (b"launched=1", b"launched=0"),
                     (b"head0=14,head1=15", b"head0=14,head1=14"),
                     (b"mid1,from=33,to=34", b"mid1,from=34,to=35"),
                     (b"sent=22,pi_status=0,lo=", b"sent=22,pi_status=0,lo=999"),
                     (b"tile=6,tiles=24", b"tile=8,tiles=24")]:
            self.assertIn(a, raw)
            with self.subTest(a=a), self.assertRaises(ValueError):
                runner.logs.verify("sd-mid", raw.replace(a, b, 1))

    def test_place_matches_slots_winners_and_wraparound(self):
        raw = placement_fixture()
        result = self.invoke("sd-place", output=raw)["result"]
        self.assertEqual([result["summary"][k]["swap_minus_normal"] for k in "ab"], [48, -48])
        self.assertEqual(result["logits"], 6144)
        self.assertTrue(result["timing_usable"])
        self.invoke("idle", output=IDLE, start="sd-place", after=self.out / "capture.json")
        for a, b in [(b"0x80062de0", b"0x800621a0"), (b"0x80416000", b"0x801b0000"),
                     (b"4896,whole=0", b"4896,whole=1"), (b"lba=14896", b"lba=14897"),
                     (b"slot=1", b"slot=0"), (b"winner=16", b"winner=17"),
                     (b"guard_bad=0", b"guard_bad=1"), (b"operand_bad=0", b"operand_bad=1"),
                     (b"hi=12,", b"hi=4294967288,"), (b"pi_idle=1", b"pi_idle=0"),
                     (b"band=22", b"band=21"), (b"source=file", b"source=synthetic")]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                runner.logs.verify("sd-place", raw.replace(a, b, 1))

    def test_cross_keeps_weight_and_slot_checks_on_both_input_pairings(self):
        raw = placement_fixture(crossed=True)
        result = self.invoke("sd-cross", output=raw)["result"]
        self.assertEqual([result["summary"][k]["cross_minus_original"] for k in "ab"], [48, -48])
        self.assertEqual(len(result["classes"]), 4)
        self.invoke("idle", output=IDLE, start="sd-cross", after=self.out / "capture.json")
        for a, b in [(b"input=a", b"input=b"), (b"cross=1", b"cross=0"),
                     (b"slot=0", b"slot=1"), (b"winner=16", b"winner=17"),
                     (b"weights=a,input=b", b"weights=a,input=a"), (b"code_zero=32", b"code_zero=1"),
                     (b"scale_pow2=1", b"scale_pow2=16"), (b"weight_pow2=1", b"weight_pow2=3"),
                     (b"dots=12288", b"dots=1"), (b"term_zero=768", b"term_zero=1"),
                     (b"dot_zero=768", b"dot_zero=12288"), (b"logit_zero=1", b"logit_zero=4")]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                runner.logs.verify("sd-cross", raw.replace(a, b, 1))
        with self.assertRaises(ValueError):
            runner.logs.verify("sd-place", raw)
        synthetic = runner.logs.verify("sd-cross", placement_fixture(synthetic=True, crossed=True))
        self.assertFalse(synthetic["timing_usable"])
        self.assertNotIn("summary", synthetic)
        self.assertEqual(synthetic["logits"], 6144)

    def test_factor_independent_input_labels_and_class_consistency(self):
        raw = placement_fixture(factor=True)
        r = self.invoke("sd-factor", output=raw)["result"]
        self.assertEqual(r["logits"], 12288)
        self.assertEqual(len(r["classes"]), 8)
        for expert in "ab":
            self.assertEqual([r["summary"][expert][k] for k in
                              ("ab_minus_aa", "ba_minus_aa", "bb_minus_aa", "interaction")],
                             [12, 24, 60, 24])
        self.invoke("idle", output=IDLE, start="sd-factor", after=self.out / "capture.json")
        for a, b in [(b"case=ab1,codes=a", b"case=ab1,codes=b"), (b"bad=0,codes=a", b"bad=0,codes=b"),
                     (b"gate_nonzero=0", b"gate_nonzero=999"), (b"code_nonzero=512", b"code_nonzero=10"),
                     (b"cutoff_with_up=0", b"cutoff_with_up=5"), (b"acc_zero=12288", b"acc_zero=1000"),
                     (b"dot_pow2=0,weight_pow2=0,mul_zero=0", b"dot_pow2=0,weight_pow2=0,mul_zero=1"),
                     (b"weights=a,codes=b", b"weights=b,codes=b"), (b"cases=8", b"cases=4")]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                runner.logs.verify("sd-factor", raw.replace(a, b, 1))
        smoke = runner.logs.verify("sd-factor", placement_fixture(synthetic=True, factor=True))
        self.assertFalse(smoke["timing_usable"])
        self.assertEqual((smoke["smoke_cases"], smoke["logits"]), (8, 12288))

    def test_place_synthetic_arithmetic_is_not_timing(self):
        raw = placement_fixture(synthetic=True)
        result = runner.logs.verify("sd-place", raw)
        self.assertEqual((result["smoke_cases"], result["logits"]), (4, 6144))
        self.assertFalse(result["timing_usable"])
        self.assertNotIn("summary", result)
        with self.assertRaises(ValueError):
            runner.logs.verify("sd-place", raw.replace(b"payload_bad=0", b"payload_bad=2", 1))


    def test_gated_two_window_trace_and_fifo(self):
        raw = duo_fixture(watch=True)
        result = self.invoke("sd-gated-watch", output=raw)["result"]
        self.assertTrue(result["trace_usable"])
        self.assertEqual([c["watch"]["on"] for c in result["cases"]], [0,1,0,1,1,0,1,0])
        self.assertEqual([len(c["jobs"]) for c in result["contrasts"]], [22, 22])
        self.assertEqual(result["recorder_effect"]["interaction"], {"head": 0, "wall": 0})
        self.assertEqual(result["clear"], 0x80039800)
        for c in result["cases"]:
            self.assertEqual(c["fifo_min_halfwords"], 2)
            self.assertTrue(c["head21"]["carried"])
            if c["watch"]["on"]:
                self.assertLess(c["handoff"]["b6_end_minus_publication"][1], 0)
                self.assertEqual(len(c["trace"]["jobs"]), 22)
        self.invoke("idle", output=IDLE, start="sd-gated-watch", after=self.out / "capture.json")
        for a, b in [(b"fast_ok=1", b"fast_ok=0"), (b"0x5b060002", b"0x5b000002"),
                     (b"0x5b060002", b"0x5b060022"), (b"min_words=2", b"min_words=4"),
                     (b"sampled=1", b"sampled=0"), (b"case=gated1,on=1", b"case=gated1,on=0"),
                     (b"clear=1,fast", b"clear=0,fast"), (b"tag=0x6202", b"tag=0x6201"),
                     (b"recorder=paired", b"recorder=off"), (b"control=0x09", b"control=0x08")]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                runner.logs.verify("sd-gated-watch", raw.replace(a, b, 1))
        empty = raw.replace(b"0x5b060002,fast_ok=1,min_words=2,sampled=1",
                            b"0x5b06001f,fast_ok=1,min_words=31,sampled=0", 1)
        result = runner.logs.verify("sd-gated-watch", empty)
        self.assertIsNone(result["cases"][0]["fifo_min_halfwords"])

    def test_gated_experts_prepare_only_after_up_join_and_poll(self):
        raw = duo_fixture(gated=True)
        result = self.invoke("sd-gated", output=raw)["result"]
        self.assertEqual(result["files"][1]["offset"], 4896)
        self.assertEqual(result["clear"], 0x80039000)
        self.assertEqual([c["gate_count"] for c in result["cases"]], [0, 55, 55, 0])
        self.assertEqual(result["summary"]["gated"]["saved_vs_base"], -57)
        for c in result["cases"]:
            self.assertEqual(c["policy"], "single")
            self.assertEqual(c["total_count"], sum(c[k + "_count"] for k in
                ("issue", "observe", "exposed_pi", "consumer", "gate", "unmarked")))
        self.invoke("idle", output=IDLE, start="sd-gated", after=self.out / "capture.json")
        for a, b in [(b"input=gated", b"input=base"), (b"input=base", b"input=gated"),
                     (b"expert=1,after=43", b"expert=0,after=43"), (b"blocks=16,sp_bytes", b"blocks=24,sp_bytes"),
                     (b"sp_bytes=1024,bad=0", b"sp_bytes=1024,bad=1"), (b"before=16,lo=", b"before=17,lo="),
                     (b"winner=17,bad=0,input=gated", b"winner=18,bad=0,input=gated"),
                     (b"winner=0,bad=0,input=base", b"winner=1,bad=0,input=base"),
                     (b"offset=4896,whole=0", b"offset=0,whole=0"), (b"clear=0x80039000", b"clear=0x80035000")]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                runner.logs.verify("sd-gated", raw.replace(a, b, 1))
        rows = raw.splitlines()
        idx = next(i for i, r in enumerate(rows) if r.startswith(b"SDOV,GATE,"))
        rows.insert(idx-1, rows.pop(idx))
        with self.assertRaises(ValueError):
            runner.logs.verify("sd-gated", b"\n".join(rows)+b"\n")

    def test_gated_always_requires_same_second_window(self):
        raw = duo_fixture(gated=True).replace(b"offset=0,whole=1", b"offset=0,whole=0")
        self.assertTrue(runner.logs.verify("sd-gated", raw)["timing_usable"])
        start = raw.split(b"SDOV,SLICE_PREFLIGHT,offset=4896", 1)[0]
        unable = (start + b"SDOV,SLICE_PREFLIGHT,offset=4896,whole=0,checked=0\n"
                  b"SDOV,UNSUPPORTED,reason=gated_window_unavailable\n"
                  b"SDOV,END,mode=fallback,cases=0,errors=0\n")
        self.assertFalse(runner.logs.verify("sd-gated", unable)["timing_usable"])
        with self.assertRaises(ValueError):
            runner.logs.verify("sd-gated", unable.replace(b"checked=0", b"checked=1"))

    def test_single_slice_reuse_requires_pi_ack_and_descriptor_changes(self):
        raw = duo_fixture(sliced=True)
        result = self.invoke("sd-slice", output=raw)["result"]
        self.assertEqual([len(c["publications"]) for c in result["cases"]], [2, 3, 3, 2])
        single = result["cases"][1]
        self.assertEqual([p["a_retired_sectors"] for p in single["publications"]], [0, 1428, 2448])
        self.assertEqual(single["transfers"][37]["offset"], 0x02000000)
        self.assertEqual(len(single["published_ticks"]), 22)
        self.invoke("idle", output=IDLE, start="sd-slice", after=self.out / "capture.json")
        alternate = runner.logs.verify("sd-slice", duo_fixture(sliced=True, alternate=True))
        self.assertEqual(alternate["files"][1]["offset"], 4896)
        for a, b in [(b"first_ack=1428", b"first_ack=1381"), (b"tail_ack=2448", b"tail_ack=2447"),
                     (b"first=11,jobs=6", b"first=11,jobs=11"), (b"equal=1,different=101", b"equal=102,different=0"),
                     (b"equal_sectors=11", b"equal_sectors=12"), (b"first=17,jobs=5", b"first=16,jobs=5"),
                     (b"whole=0,checked=1", b"whole=1,checked=1"),
                     (b"index=28,part=0,offset=33554432", b"index=28,part=0,offset=34865152")]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                runner.logs.verify("sd-slice", raw.replace(a, b, 1))
        # Move publication ahead of the join that actually retires the data.
        rows = raw.splitlines()
        idx = next(i for i, r in enumerate(rows) if b"first=11,jobs=6" in r)
        rows.insert(idx-2, rows.pop(idx))
        with self.assertRaises(ValueError):
            runner.logs.verify("sd-slice", b"\n".join(rows)+b"\n")

    def test_no_distinct_slice_descriptor_stays_unpriced(self):
        start = duo_fixture(sliced=True).split(b"SDOV,SLICE_PREFLIGHT", 1)[0]
        for alternate in (b"whole=0,checked=0", b"whole=2,checked=1"):
            raw = start + (b"SDOV,SLICE_PREFLIGHT,offset=0,whole=2,checked=1\n"
                           b"SDOV,SLICE_PREFLIGHT,offset=4896," + alternate + b"\n"
                           b"SDOV,SLICE_UNSUPPORTED,reason=identical_descriptor,jobs=2\n"
                           b"SDOV,UNSUPPORTED,reason=identical_descriptor\n"
                           b"SDOV,END,mode=fallback,cases=0,errors=0\n")
            self.assertFalse(runner.logs.verify("sd-slice", raw)["timing_usable"])
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-slice", raw.replace(b"jobs=2\n", b"jobs=1\n"))

    def test_two_bundle_publication_boundaries_and_replay(self):
        raw = duo_fixture()
        result = self.invoke("sd-duo", output=raw)["result"]
        self.assertEqual([c["publications"][1]["band"] for c in result["cases"]], [28, 1, 0, 0, 1, 28])
        for case in result["cases"]:
            self.assertEqual(len(case["transfers"]), 74)
            self.assertEqual(len(case["observed_ticks"]), 22)
            self.assertEqual(case["consumer_count"], 56*90)
            self.assertEqual(case["exposed_pi_count"], 20*10 + 54*5)
            self.assertEqual(case["look_count"], 54)
            self.assertGreater(case["b_first_pi"], case["a_end"])
        self.invoke("idle", output=IDLE, start="sd-duo", after=self.out / "capture.json")
        for a, b in [(b"cart=0x02140000", b"cart=0x02000000"), (b"lba=6544", b"lba=6545"),
                     (b"bundle=b,source_lba=4097", b"bundle=b,source_lba=4096"),
                     (b"dispatch_head=9", b"dispatch_head=11"), (b"first=11,jobs=11", b"first=10,jobs=11"),
                     (b"b_guard=0", b"b_guard=1"), (b"winner=46,", b"winner=45,"),
                     (b"offset=34865152,", b"offset=33554432,"), (b"from=28,to=29", b"from=27,to=28"),
                     (b"head=0,sent=11", b"head=11,sent=11"), (b"disarmed=1", b"disarmed=0")]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                runner.logs.verify("sd-duo", raw.replace(a, b, 1))

    def test_cache_pair_pins_reducer_addresses_and_shared_helpers(self):
        raw = sd_fixture(cache=True)
        result = self.invoke("sd-cache", output=raw)["result"]
        self.assertEqual([c["entry"] for c in result["cases"]],
                         [0x8003ef60, 0x80035000, 0x80035000, 0x8003ef60])
        self.assertEqual(result["summary"]["hybrid"]["saved"], 0)
        self.assertTrue(all(c["look_count"] == 27 for c in result["cases"]))
        self.invoke("idle", output=IDLE, start="sd-cache", after=self.out / "capture.json")
        for a, b in [(b"entry=0x8003ef60", b"entry=0x80035000"),
                     (b"id=clear", b"id=alias"), (b"load=0x8002b0a0", b"load=0x8002b0c0")]:
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-cache", raw.replace(a, b, 1))

    def test_terminal_window_is_a_visibility_diagnostic(self):
        raw = sd_fixture(retire=True)
        result = self.invoke("sd-retire", output=raw)["result"]
        self.assertTrue(result["trace_usable"])
        self.assertFalse(result["throughput_usable"])
        self.assertNotIn("summary", result)
        self.assertEqual(len(result["contrasts"]), 4)
        for i, c in enumerate(result["cases"]):
            p = c["probe"]
            self.assertEqual(p["reads"], 1 if i < 8 else 2)
            self.assertEqual(p["reached_by_single"], i >= 8)
            if c["watch"]["on"]:
                self.assertEqual(p["fixed_in_window"], i < 8)
        self.invoke("idle", output=IDLE, start="sd-retire", after=self.out / "capture.json")
        for a, b in [(b"reads=2", b"reads=1"), (b"after=11", b"after=10"),
                     (b"pi=0x0", b"pi=0x1"), (b"begin=2449990", b"begin=2449989"),
                     (b"dense=1,", b"dense=0,"), (b"single=2597300", b"single=2597301"),
                     (b"lo=2587990", b"lo=2587989"), (b"cases=16", b"cases=8")]:
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-retire", raw.replace(a, b, 1))

    def test_sd_watch_balances_recorder_with_identical_prefetch_rules(self):
        raw = sd_fixture(watch=True)
        result = self.invoke("sd-watch", output=raw)["result"]
        self.assertTrue(result["trace_usable"])
        for pair in result["contrasts"]:
            self.assertEqual(len(pair["jobs"]), 11)
            self.assertLess(pair["jobs"][-1]["raw_close"][0], 0)
            self.assertGreater(pair["jobs"][-1]["raw_close"][1], 0)
        self.assertEqual(result["recorder_effect"]["interaction"], {"wall": 0, "head": 0})
        self.assertEqual([c["watch"]["on"] for c in result["cases"]], [0, 1, 0, 1, 1, 0, 1, 0])
        for c in result["cases"]:
            self.assertEqual(len(c["launch_ids"]), 27 if c["policy"] == "look" else 0)
            if c["watch"]["on"]:
                self.assertEqual(len(c["trace"]["jobs"]), 11)
                self.assertGreater(c["trace"]["jobs"][-1]["observation_tail_count"][0], 0)
        self.invoke("idle", output=IDLE, start="sd-watch", after=self.out / "capture.json")
        for old, new in [(b"vi_in=178", b"vi_in=176"), (b"on=1,vi_in", b"on=0,vi_in"),
                         (b"0x6202", b"0x6201"), (b"clear=1", b"clear=0"),
                         (b"TRC,look1", b"TRC,look2"), (b"0:8191:0 ", b"")]:
            self.assertIn(old, raw)
            with self.assertRaises(ValueError):
                runner.logs.verify("sd-watch", raw.replace(old, new, 1))

    def test_sd_watch_keeps_guest_measurements_if_profile_is_ambiguous(self):
        raw = sd_fixture(watch=True)
        raw = raw.replace(b":3 5:", b":1 5:", 1)
        result = runner.logs.verify("sd-watch", raw)
        self.assertTrue(result["timing_usable"])
        self.assertFalse(result["trace_usable"])
        self.assertIn("ambiguous job boundaries", result["cases"][1]["trace"]["problems"])

    def test_sd_prefetch_uses_only_the_first_released_piece(self):
        raw = sd_fixture(look=True)
        result = self.invoke("sd-look", output=raw)["result"]
        for c in result["cases"]:
            look = c["case"].startswith("look")
            self.assertEqual(len(c["transfers"]), 37)
            self.assertEqual(c["look_count"], 27 if look else 0)
            self.assertEqual(c["nested_count"], 27*17 if look else 0)
            self.assertEqual(c["look_exposed_count"], 27*6 if look else 0)
            self.assertEqual(c["consumer_count"]+c["look_setup_count"]+c["unmarked_count"],
                             c["other_count"])
        self.invoke("idle", output=IDLE, start="sd-look", after=self.out / "capture.json")
        deferred = runner.logs.verify("sd-look", sd_fixture(look=True, late=True))
        self.assertEqual(deferred["summary"]["hybrid"]["look"]["look_count"], 26)
        self.assertNotIn("nested_band", deferred["cases"][1]["transfers"][1])
        for old, new in ((b"from=0,to=1", b"from=0,to=2"), (b",status=8,ok=1", b",status=1,ok=1"),
                         (b"chunk=file_first", b"chunk=both"), (b"from=0,to=1", b"from=1,to=1")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("sd-look", raw.replace(old, new, 1))
        rows = raw.splitlines(keepends=True)
        i = next(i for i, line in enumerate(rows) if line.startswith(b"SDOV,RSP_LOOK,"))
        with self.assertRaises(ValueError):
            runner.logs.verify("sd-look", b"".join(rows[:i]+rows[i+1:]))
        join = rows[i].split(b"join_lo=")[1].split(b",")[0]
        rows[i] = rows[i].replace(b"join_lo="+join, b"join_lo="+str(int(join)-3).encode())
        with self.assertRaises(ValueError):
            runner.logs.verify("sd-look", b"".join(rows))

    def test_sd_rsp_real_consumer_boundaries(self):
        raw = sd_fixture(rsp=True)
        result = self.invoke("sd-rsp", output=raw)["result"]
        self.assertEqual(result["file_sector"], 2448)
        self.assertEqual(result["summary"]["hybrid"]["band"]["consumer_count"], 28*17)
        for c in result["cases"]:
            self.assertEqual(len(c["transfers"]), 37)
            self.assertEqual(sum(b["calls"] for b in c["consumer_spans"]), 576)
            self.assertEqual(c["consumer_spans"][-1]["end"], c["total_count"])
            self.assertEqual(c["unmarked_count"]+c["consumer_count"], c["other_count"])
        self.invoke("idle", output=IDLE, start="sd-rsp", after=self.out / "capture.json")
        for before, after in ((b"role=gate", b"role=down"), (b",calls=16", b",calls=24"),
                              (b"winner=1,bad=0", b"winner=2,bad=0"),
                              (b"winner=28,bad=0", b"winner=28,bad=1"),
                              (b"rsp_bad=0", b"rsp_bad=1"), (b"band=12,role=up", b"band=13,role=up"),
                              (b"role=gate,offset=0,", b"role=gate,offset=512,")):
            self.assertIn(before, raw)
            with self.subTest(before=before), self.assertRaises(ValueError):
                runner.logs.verify("sd-rsp", raw.replace(before, after, 1))
        lines = raw.splitlines(keepends=True)
        first = next(i for i, line in enumerate(lines) if line.startswith(b"SDOV,RSP,"))
        last = next(i for i, line in enumerate(lines) if line.startswith(b"SDOV,CASE_END,"))
        with self.assertRaises(ValueError):
            runner.logs.verify("sd-rsp", b"".join(lines[:first]+lines[first+1:]))
        hi = lines[last-1].split(b",hi=")[1].split(b",")[0]
        lines[last-1] = lines[last-1].replace(b",hi="+hi, b",hi="+str(int(hi)-1).encode())
        with self.assertRaises(ValueError):
            runner.logs.verify("sd-rsp", b"".join(lines))

    def test_sd_rsp_fallback_requires_arithmetic_and_never_prices_sd(self):
        sd = runner.logs.q8_sd_log
        records = [sd.BOOT, sd.EXTENT_PLAN, sd.WINDOW, sd.RSP_PLAN,
                   "SDOV,UNSUPPORTED,reason=sc64_signature", sd.RSP_RAW, sd.RSP_SMOKE, sd.FALLBACK]
        raw = ("\n".join(records)+"\n").encode()
        self.assertFalse(runner.logs.verify("sd-rsp", raw)["timing_usable"])
        with self.assertRaises(ValueError):
            runner.logs.verify("sd-rsp", raw.replace(b"logits=1792", b"logits=1"))
        with self.assertRaises(ValueError):
            runner.logs.verify("window", raw)

    def test_sd_window_uses_an_independent_range_and_long_descriptors(self):
        raw = sd_fixture(window=True)
        result = self.invoke("window", output=raw)["result"]
        self.assertEqual(result["file_sector"], 2448)
        self.assertEqual(len(result["cases"]), 20)
        for kind, expected in (("hybrid", 11), ("compact", 10)):
            sectors = result["summary"][kind]["sectors"]
            self.assertEqual((sum(sectors), max(sectors), len(sectors)), (2448, 256, expected))
            for c in result["cases"]:
                if c["geometry"] == kind:
                    self.assertEqual((len(c["observed_ticks"]), len(c["transfers"])), (expected, 37))
        self.invoke("idle", output=IDLE, start="window", after=self.out / "capture.json")
        for old, new in ((b"offset=2448", b"offset=0"), (b"kind=hybrid,jobs=11", b"kind=compact,jobs=11"),
                         (b"kind=compact,jobs=10", b"kind=compact,jobs=11")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("window", raw.replace(old, new, 1))

    def test_extent_byte_fences(self):
        raw = sd_fixture(extent=True)
        result = self.invoke("extent", output=raw)["result"]
        self.assertEqual([len(c["observed_ticks"]) for c in result["cases"]],
                         [153]*4 + [28]*4 + [12]*4)
        self.assertTrue(all(len(c["transfers"]) == 37 for c in result["cases"]))
        for kind in ("short", "natural", "uniform"):
            c = result["summary"][kind]
            self.assertGreaterEqual(c["full"]["first_pi"], c["full"]["last_head"])
            self.assertLess(c["band"]["first_pi"], c["band"]["last_head"])
        self.invoke("idle", output=IDLE, start="extent", after=self.out / "capture.json")
        for old, new in ((b"kind=natural,jobs=28", b"kind=natural,jobs=12"),
                         (b"source_lba=65537", b"source_lba=65664"),
                         (b"source_lba=65537", b"source_lba=65538"),
                         (b"tail=16", b"tail=0"), (b"reads=20", b"reads=19"),
                         (b"bad=0,ok=1", b"bad=1,ok=1"), (b"sd_bad=0", b"sd_bad=1")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("extent", raw.replace(old, new, 1))

    def test_sd_paged_replay_and_explicit_restore(self):
        data = self.invoke("sd", output=sd_fixture().replace(b"\n", b"\n\0"))
        result = data["result"]
        self.assertEqual(len(result["cases"]), 8)
        first = result["cases"][0]
        self.assertEqual(first["observed_ticks"][:7], [6]*7)
        self.assertEqual(len(first["observed_ticks"]), 153)
        self.assertEqual(len(first["band_ready_ticks"]), 28)
        self.assertEqual(len(first["transfers"]), 37)
        self.assertEqual(len(result["cases"][4]["transfers"]), 69)
        self.assertLess(result["pairs"][1]["band_first_count"], result["pairs"][1]["full_first_count"])
        self.invoke("idle", output=IDLE, start="sd", after=self.out / "capture.json")

    def test_sd_fallback_no_timing(self):
        sd = runner.logs.q8_sd_log
        records = [sd.BOOT, "SDOV,UNSUPPORTED,reason=extent", sd.FALLBACK]
        data = self.invoke("sd", output=("\n".join(records)+"\n").encode())
        self.assertFalse(data["result"]["timing_usable"])
        self.assertEqual(data["terminal"], sd.FALLBACK)
        self.invoke("idle", output=IDLE, start="sd", after=self.out / "capture.json")

    def test_consumer_validates_calibration_advanced_and_empty_heads(self):
        raw = sd_fixture(consumer=True)
        data = self.invoke("consumer", output=raw)["result"]
        self.assertEqual(len(data["calibration"]), 28)
        self.assertEqual(data["calibration"][0]["count"], 5)
        self.assertEqual(len(data["cases"]), 8)
        self.assertEqual(data["cases"][0]["consumer_spans"], [])
        for delta in data["on_minus_off"]:
            self.assertEqual(delta["consumer_count"], 28*7)
            self.assertEqual(delta["invalidate_count"], 28*2)
            self.assertEqual(delta["total_count"], 28*8)
            self.assertEqual(delta["first_ready"], 0)
        self.invoke("idle", output=IDLE, start="consumer", after=self.out / "capture.json")
        for old, new in ((b"checksum_bad=0", b"checksum_bad=1"), (b"sum=13", b"sum=14"),
                         (b"expected=13", b"expected=12"), (b"empty=1,", b"empty=2,"),
                         (b"CONSUME,", b"IDLE,"), (b"status=8,", b"status=12,"),
                         (b"enabled=1", b"enabled=0"), (b"jobs=0", b"jobs=1"),
                         (b"sent=63", b"sent=62"), (b"status=0x8000003f", b"status=0xc000003f")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                self.assertIn(old, raw)
                runner.logs.verify("consumer", raw.replace(old, new, 1))

    def test_volume_keeps_same_cadence_without_assuming_background(self):
        raw = sd_fixture(volume=True, empty=517)
        data = self.invoke("volume", output=raw)["result"]
        self.assertEqual(len(data["cases"]), 12)
        for case, n in zip(data["cases"][::4], (0, 32, 48)):
            self.assertEqual(len(case["transfers"]), 37+n)
            self.assertEqual(case["background_bytes"], n * 32768)
            self.assertEqual(case["empty_omitted"], 5)
        self.invoke("idle", output=IDLE, start="volume", after=self.out / "capture.json")
        for old, new in ((b"VOLUME,bg=1048576", b"VOLUME,bg=0"),
                         (b"VOLUME,bg=0,burst=32768", b"VOLUME,bg=0,burst=16384"),
                         (b"cases=12", b"cases=8"), (b"CONSUMER_ARM,case=on2", b"CONSUMER_ARM,case=off3")):
            with self.assertRaises(ValueError):
                runner.logs.verify("volume", raw.replace(old, new, 1))

    def test_join_counts_the_overlap_once_and_checks_the_order(self):
        raw = sd_fixture(join=True)
        out = self.invoke("join", output=raw)["result"]
        self.assertEqual(out["overlap_minus_serial"]["total_count"], -28*8)
        for c in out["cases"]:
            self.assertEqual(len(c["joins"]), 28)
            self.assertEqual(len(c["transfers"]), 37+64)
            self.assertEqual(c["consumer_count"], 196)
            self.assertEqual(c["nested_count"], 196 if c["overlap"] else 0)
            self.assertEqual(c["joined_wait_count"], 28 if c["overlap"] else 280)
            self.assertEqual(sum(c[k] for k in ("issue_count", "observe_count", "pi_count",
                             "pi_setup_count", "pi_ack_count", "consumer_count", "marked_idle_count",
                             "unmarked_count")), c["total_count"])
        self.invoke("idle", output=IDLE, start="join", after=self.out / "capture.json")
        for old, new in ((b"overlap=0", b"overlap=1"), (b"index=2,band=0,", b"index=2,band=2,"),
                         (b"JOIN,case=overlap1", b"PI,case=overlap1"), (b"cases=4", b"cases=8")):
            self.assertIn(old, raw)
            with self.assertRaises(ValueError):
                runner.logs.verify("join", raw.replace(old, new, 1))
        for name in ("serial0", "overlap2"):
            line = next(s for s in raw.splitlines() if s.startswith(f"SDOV,JOIN,case={name}".encode()))
            times = dict(c.split(b"=") for c in line.split(b",")[2:])
            bad = (line.replace(b"hi="+times[b"hi"], b"hi="+str(int(times[b"hi"])+3).encode())
                   if name == "serial0" else line.replace(b"wait="+times[b"wait"], b"wait="+times[b"launched"]))
            with self.assertRaises(ValueError):
                runner.logs.verify("join", raw.replace(line, bad, 1))

    def test_consumer_caps_empty_poll_detail_without_losing_busy_time(self):
        raw = sd_fixture(consumer=True, empty=517)
        case = runner.logs.verify("consumer", raw)["cases"][0]
        self.assertEqual(case["empty_omitted"], 5)
        self.assertEqual(case["empty_omitted_count"], 10)
        self.assertEqual(case["observe_count"], 1078)
        with self.assertRaises(ValueError):
            runner.logs.verify("consumer", raw.replace(b"empty_omitted_count=10", b"empty_omitted_count=9", 1))

    def test_consumer_separates_calibration_and_actual_occupancy(self):
        import q8_sd_replay
        baseline = {"samples": [dict(background_bytes=0, case="full0", first_published=12100,
                                     head_batches=153, observe=155000, polls=1000, issue=55300,
                                     first_head=43000, final_head=4330000, other=2400000)]}
        result = q8_sd_replay.consumer(sd_fixture(consumer=True), baseline)
        self.assertEqual(result["calibration"], [5]*28)
        for pair in result["pairs"]:
            self.assertEqual(pair["observed_band_counts"], [7]*28)
            self.assertEqual(pair["delta"]["consumer_count"], 196)
            self.assertEqual(pair["delta"]["total"], 224)
            self.assertEqual(pair["calibrated"]["delta"]["first_ready"], [0, 0])
            self.assertEqual(pair["observed_service"]["delta"]["first_ready"], [0, 0])

    def test_volume_keeps_prior_and_measured_counts_distinct(self):
        import q8_sd_replay
        baseline = {"samples": [dict(background_bytes=0, case="full0", first_published=12100,
                                     head_batches=153, observe=155000, polls=1000, issue=55300,
                                     first_head=43000, final_head=4330000, other=2400000)]}
        prior = {"pairs": [dict(background_kib=kib, observed_band_counts=[kib*2000]*28)
                           for kib in (16, 32)]}
        result = q8_sd_replay.volume(sd_fixture(volume=True), baseline, prior)
        self.assertEqual(result["frozen_counts"], [64000]*28)
        for p in result["pairs"]:
            self.assertEqual(p["observed_band_counts"], [7]*28)
            on = p["on"]
            self.assertEqual(on["tail_background_pi_count"], 5*on["tail_background_requests"])
            self.assertEqual(on["total"], on["expert_or_consumer_end"] + on["tail_other_count"]
                             + on["tail_background_pi_count"])
            self.assertEqual(p["frozen"]["on"]["residual"]["total"][0],
                             on["total"]-p["frozen"]["on"]["predicted"]["total"][1])
        self.assertEqual(result["pairs"][0]["on"]["tail_background_requests"], 0)
        self.assertEqual(result["one_and_a_half_minus_one"]["on"]["tail_background_requests"], 16)

    def test_join_pairs_observe_wait_and_tail_separately(self):
        import q8_sd_replay
        baseline = {"samples": [dict(background_bytes=0, case="full0", first_published=12100,
                                     head_batches=153, observe=155000, polls=1000, issue=55300,
                                     first_head=43000, final_head=4330000, other=2400000)]}
        prior = {"pairs": [dict(background_kib=32, observed_band_counts=[64000]*28)]}
        out = q8_sd_replay.joined(sd_fixture(join=True), baseline, prior)
        self.assertEqual(out["saved_count"], 224)
        self.assertEqual(out["serial"]["joined_wait_count"], 280)
        self.assertEqual(out["overlap"]["joined_wait_count"], 28)
        self.assertEqual(out["delta"]["consumer_count"], 0)
        self.assertEqual(out["observed_band_counts"]["overlap"], [7]*28)
        self.assertEqual(out["frozen_counts"], [64000]*28)
        for sample in out["samples"]:
            self.assertEqual(sample["expert_or_consumer_end"],
                             max(sample["consumer_spans"][-1]["end"], sample["joins"][-1]["end"]))
            self.assertEqual(sample["total"], sample["expert_or_consumer_end"] +
                             sample["tail_background_pi_count"] + sample["tail_other_count"])

    def test_three_cadences_keep_identical_bytes(self):
        raw = sd_fixture(True)
        data = self.invoke("cadence", output=raw)
        self.assertEqual(len(data["result"]["cases"]), 12)
        for case, n in zip(data["result"]["cases"][::4], (128, 64, 32)):
            self.assertEqual(len(case["transfers"]), 37+n)
            self.assertEqual(sum(p["bytes"] for p in case["transfers"]), 1253376+2097152)
        self.invoke("idle", output=IDLE, start="cadence", after=self.out / "capture.json")
        for old, new in ((b"burst=16384", b"burst=65536"), (b"bytes=16384", b"bytes=65536"),
                         (b"offset=0x00064000", b"offset=0x00060000"), (b"guard=16", b"guard=1")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("cadence", raw.replace(old, new, 1))

    def test_cadence_residuals_use_correct_arms_without_consumer(self):
        import q8_sd_replay
        raw = sd_fixture(True)
        controls = {"fits": []}
        for tick in (10, 12):
            arms = [dict(background_kib=kib, background_bytes=2**21, full_bundle=full,
                         consumer_count_per_equivalent=consumer, first_pi_start=tick, first_ready=tick,
                         background_before_first_pi=2048//kib if full else 0, total=tick+consumer,
                         seventh_head=tick, final_head=tick, last_ready=tick, issue_count=tick,
                         observe_count=tick, polls=tick)
                    for kib in (16, 32, 64) for full in (True, False) for consumer in (0, 50)]
            controls["fits"].append({"arms": arms})
        checked = q8_sd_replay.cadence(raw, controls)
        self.assertEqual(len(checked["samples"]), 12)
        for trial in checked["samples"]:
            t = trial["actual"]["total"]
            self.assertEqual(trial["residual"]["total"], [t-12, t-10])
            self.assertEqual(trial["scenarios"]["background_before_first_pi"],
                             [2048//trial["background_kib"] if trial["case"].startswith("full") else 0]*2)
        controls["fits"][0]["arms"].pop(0)
        with self.assertRaisesRegex(ValueError, "missing or duplicate"):
            q8_sd_replay.cadence(raw, controls)

    def test_sd_tick_replay_uses_each_arm_observations(self):
        import q8_sd_replay
        result, inputs = q8_sd_replay.compare(sd_fixture())
        self.assertEqual(len(result["samples"]), 8)
        self.assertEqual(len(inputs), 8)
        self.assertEqual(result["pairs"][0]["background_bytes"], 0)
        self.assertEqual(result["pairs"][1]["background_bytes"], 2**21)
        # The fixture omits idle time, so early readiness alone saves no wall.
        self.assertEqual(result["pairs"][0]["saved_count"], 0)
        self.assertLess(result["pairs"][0]["band_first_ready"], result["pairs"][0]["full_first_ready"])
        for case, actual in zip(inputs, result["samples"]):
            self.assertEqual(case["observed_ticks"][6], actual["seventh_head"])
            self.assertEqual(case["band_ready_ticks"][-1], actual["last_ready"])
            self.assertEqual(actual["legacy_wall_residual"], actual["total"]-actual["legacy_total"])
        sd = runner.logs.q8_sd_log
        text = ("\n".join([sd.BOOT, "SDOV,UNSUPPORTED,reason=extent", sd.FALLBACK])+"\n").encode()
        with self.assertRaisesRegex(ValueError, "unavailable"):
            q8_sd_replay.compare(text)

    def test_sd_invalid_progress_or_timing(self):
        data = sd_fixture()
        for old, new in [(b"jobs=63", b"jobs=64"), (b"head=7", b"head=8"),
                         (b"first=0,jobs=7", b"first=1,jobs=7"),
                         (b"sectors=2448", b"sectors=2048"), (b"disarmed=1", b"disarmed=0"),
                         (b"sd_bad=0", b"sd_bad=1"), (b"pi_bad=0", b"pi_bad=1"),
                         (b"overflow=0", b"overflow=1"), (b"part=1", b"part=2"),
                         (b"bytes=52224", b"bytes=52220"), (b"observe=44", b"observe=43"),
                         (b"case=full0", b"case=band1"), (b"kind=background", b"kind=expert"),
                         (b"offset=0x02000000", b"offset=0x02000008"),
                         (b"lo=4294967286", b"lo=9"), (b"cases=8", b"cases=7")]:
            with self.subTest(old=old):
                changed = data.replace(old, new, 1)
                self.assertNotEqual(changed, data)
                with self.assertRaises(ValueError):
                    runner.logs.verify("sd", changed)

    def test_pi_abba_wrap_and_explicit_restore(self):
        data = self.invoke("pi", output=pi_fixture())
        result = data["result"]
        self.assertEqual(result["recorder_delta_count"], 0)
        self.assertEqual(result["off_count"], 38)
        self.assertTrue(result["timing_usable"])
        on = result["cases"]["on1"]
        self.assertIn("offset_ns", on["trace"])
        self.assertEqual(on["windows"]["weights"]["latch_to_end_ns"], 440)
        self.assertNotIn("median_128B_ns", on["windows"]["weights"])
        self.assertEqual(self.link.aux.count(runner.REBOOT), 1)
        self.invoke("idle", output=IDLE, start="pi", after=self.out / "capture.json")

    def test_holdout_does_not_accept_the_original_positions(self):
        raw = phase_fixture(holdout=True)
        result = self.invoke("holdout", output=raw)["result"]
        self.assertEqual(result["phases"]["a2b1"]["target"], 390)
        self.assertEqual(result["phases"]["b2a2"]["target"], 134)
        self.assertEqual(result["phases"]["b2a2"]["edges"]["ref_edge"]["target"], 146)
        self.invoke("idle", output=IDLE, start="holdout", after=self.out / "capture.json")
        with self.assertRaises(ValueError):
            runner.logs.verify("holdout", phase_fixture(anchor=True))
        with self.assertRaises(ValueError):
            runner.logs.verify("anchor", raw)

    def test_dither_keeps_a_single_reference_and_two_reverse_placements(self):
        raw = phase_fixture(dither=True)
        out = self.invoke("dither", output=raw)["result"]
        self.assertEqual(list(out["by_phase"]), ["low", "high"])
        self.assertEqual(out["phases"]["high2"]["target"], 132)
        self.assertEqual(out["phases"]["low0"]["target"], 128)
        self.assertEqual(out["phases"]["low2"]["phase"], "b2a")
        self.invoke("idle", output=IDLE, start="dither", after=self.out / "capture.json")
        self.assertFalse(runner.logs.verify("dither", phase_fixture(True, dither=True))["timing_usable"])
        for before, after in ((b"low_target=128", b"low_target=130"), (b"target=146", b"target=144"),
                              (b"phase=b2a", b"phase=a2b"), (b"target=132,vi_in", b"target=128,vi_in")):
            with self.assertRaises(ValueError):
                runner.logs.verify("dither", raw.replace(before, after, 1))

    def test_short_preceding_pauses_have_a_distinct_endpoint(self):
        detect = runner.logs.q8_pi_log.shoulder_index
        pauses = [460]*3 + [530, 450]*6 + [730]*5
        self.assertEqual(detect(pauses, 15, lambda i: True), 3)
        self.assertIsNone(detect(pauses, 15, lambda i: i > 3))
        self.assertIsNone(detect(pauses, 14, lambda i: True))
        pauses[10] = 650
        self.assertIsNone(detect(pauses, 15, lambda i: True))

    def test_phase_anchors_keep_launch_and_reference_separate(self):
        raw = phase_fixture(anchor=True)
        data = self.invoke("anchor", output=raw)["result"]
        for row in data["phases"].values():
            self.assertEqual(row["reference_count"], [23805, 23875])
            self.assertEqual(row["request_to_pi"], [365, 400])
            self.assertEqual(row["pi_to_len"], [2, 6])
            self.assertEqual(row["reference_after_pi_start"], [23405, 23510])
        self.invoke("idle", output=IDLE, start="anchor", after=self.out / "capture.json")
        self.assertFalse(runner.logs.verify("anchor", phase_fixture(True, anchor=True))["timing_usable"])
        for old, new in ((b"prev=385", b"prev=383"), (b"raw=387", b"raw=386"),
                         (b"ref_edge", b"request"), (b"vi_raw=387", b"vi_raw=385"),
                         (b"len_lo=4294967228", b"len_lo=4294967246")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("anchor", raw.replace(old, new, 1))
        with self.assertRaises(ValueError):
            runner.logs.verify("mixed", raw)

    def test_long_pause_change_detector_distinguishes_isolated_refresh(self):
        detect = runner.logs.q8_pi_log.pause_edge
        active, blank = [450, 790]*105, [450]*88 + [1250] + [450]*88
        self.assertEqual(detect(active+blank, initial_active=True), 210)
        self.assertEqual(detect(blank+[790, 450]*100, initial_active=False), len(blank))
        self.assertIsNone(detect([450]*768, initial_active=True))

    def test_mixed_vi_checks_placement_without_requiring_predicted_crossing(self):
        raw = phase_fixture(mixed=True)
        data = self.invoke("mixed", output=raw)["result"]
        self.assertEqual(data["cases"]["a2b0"]["between_count"], 41)
        self.assertEqual(data["cases"]["b2a1"]["wall_count"], 79)
        self.assertEqual(data["by_phase"]["b2a"]["on_count"], 38)
        self.invoke("idle", output=IDLE, start="mixed", after=self.out / "capture.json")
        missed = raw.replace(b"vi_mid=434,vi_out=440", b"vi_mid=390,vi_out=392")
        self.assertTrue(runner.logs.verify("mixed", missed)["timing_usable"])
        self.assertFalse(runner.logs.verify("mixed", phase_fixture(True, True))["timing_usable"])
        for old, new in ((b"vi_in=371", b"vi_in=372"), (b"vi_mid=434", b"vi_mid=442"),
                         (b"vi_out=440", b"vi_out=526"), (b"v_sync=525", b"v_sync=625"),
                         (b"target=112", b"target=114"), (b"phase=a2b", b"phase=b2a")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("mixed", raw.replace(old, new, 1))
        with self.assertRaises(ValueError):
            runner.logs.verify("mixed", phase_fixture())

    def test_vi_phase_matched(self):
        data = self.invoke("phase", output=phase_fixture())
        self.assertEqual(data["terminal"], runner.logs.q8_pi_log.PHASE_END)
        self.assertEqual(len(data["result"]["phases"]), 8)
        self.assertEqual(data["result"]["by_phase"]["blank"]["off_count"], 38)
        self.assertEqual(data["result"]["by_phase"]["active"]["on_count"], 38)
        self.invoke("idle", output=IDLE, start="phase", after=self.out / "capture.json")
        fallback = runner.logs.verify("phase", phase_fixture(True))
        self.assertFalse(fallback["timing_usable"])
        self.assertNotIn("by_phase", fallback)

    def test_phase_reject_wrong_scanline_and_timing(self):
        data = phase_fixture()
        for old, new in ((b"vi_out=102", b"vi_out=144"), (b"vi_in=177", b"vi_in=22"),
                         (b"on=1", b"on=0"), (b"latency=40", b"latency=4"),
                         (b"start=144", b"start=122"), (b"target=32", b"target=0"),
                         (b"ok=1", b"ok=0"), (b"blank1", b"active2")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("phase", data.replace(old, new, 1))
        with self.assertRaises(ValueError):
            runner.logs.verify("phase", pi_fixture(True))

    def test_checked_break_reducer(self):
        raw = break_reducer()
        result = self.invoke("break", output=raw)["result"]
        self.assertEqual(len(result["padded_passes"]), 24)
        self.assertEqual(result["intr_delta_count"]["live_pos_fp16"]["band_total"], 0)
        self.assertTrue(all(len(b["totals"]) == 6 for b in result["bands"].values()))
        self.invoke("idle", output=IDLE, start="break", after=self.out / "capture.json")
        for old, new in ((b"cpu_irq=1", b"cpu_irq=0"), (b"sp_irq_mask=1", b"sp_irq_mask=0"),
                         (b"0x43", b"0x03"), (b"0x03", b"0x07"), (b"intr_break=0", b"intr_break=1"),
                         (b"BREAK_RESTORE", b"MISSING"), (b"calls=48,sums=3072", b"calls=48,sums=3071")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("break", raw.replace(old, new, 1))
        with self.assertRaises(ValueError):
            runner.logs.verify("padded", raw)
        with self.assertRaises(ValueError):
            runner.logs.verify("break", padded_reducer())

    def test_checked_padded_reducer(self):
        data = padded_reducer()
        r = runner.logs.verify("padded", data)
        self.assertEqual(len(r["padded_passes"]), 24)
        self.assertEqual(r["padded_passes"][0]["last"], 0)
        self.assertEqual(len(r["bands"]["live_pos_fp16"]["totals"]), 6)
        with self.assertRaisesRegex(ValueError, "identity"):
            runner.logs.verify("reduce", data)
        with self.assertRaisesRegex(ValueError, "identity"):
            runner.logs.verify("padded", reducer())
        for old, new in ((b"quantized=0", b"quantized=1"), (b"vi_out=33", b"vi_out=1024"),
                         (b"last=0", b"last=4294967295"), (b"end=1,", b"end=2,"),
                         (b"pass=23", b"pass=22"), (b"reduce=3", b"reduce=4")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("padded", data.replace(old, new, 1))

    def test_plane_cadence_excludes_startup_and_saturated_counts(self):
        rows = pi_fixture().replace(b"events=10", b"events=57").replace(
            b"1:10:240 2:12:12", b"1:10:240 2:75:75" + b" 2:247:45" * 47)
        plane = runner.logs.verify("pi", rows)["cases"]["on1"]["windows"]["scales"]
        self.assertEqual(plane["intervals"], 47)
        self.assertEqual(plane["median_128B_ns"], 2470)
        self.assertEqual(plane["pause_sum_ns"], 450 * 47)
        self.assertEqual(plane["mean_nonpause_ns"], 2020)
        broken = rows.replace(b"2:247:45", b"2:247:4095", 1)
        plane = runner.logs.verify("pi", broken)["cases"]["on1"]["windows"]["scales"]
        self.assertNotIn("pause_sum_ns", plane)

    def test_unsupported_fallback_is_not_a_profile(self):
        data = self.invoke("pi", output=pi_fixture(True))
        self.assertFalse(data["result"]["timing_usable"])
        self.assertNotIn("off_count", data["result"])
        self.assertEqual(data["terminal"], runner.logs.q8_pi_log.FALLBACK)
        self.invoke("idle", output=IDLE, start="pi", after=self.out / "capture.json")

    def test_bad_pi_capture(self):
        changes = [(b"events=10", b"events=12"), (b"lost=0", b"lost=1"),
                   (b"control=0x15", b"control=0x1d"), (b"count=19", b"count=18"),
                   (b"bad=0\nMARK", b"bad=1\nMARK"), (b"24836", b"24835"),
                   (b"arm=padded", b"arm=immediate"), (b"3:32:24576", b"3:32:24575"),
                   (b"cases=4", b"cases=1"), (b"1:10:192", b"1:10:191")]
        for old, new in changes:
            trace = pi_fixture().replace(old, new, 1)
            self.assertNotEqual(trace, pi_fixture())
            with self.subTest(old=old), self.assertRaises(ValueError):
                runner.logs.verify("pi", trace)


if __name__ == "__main__":
    unittest.main()

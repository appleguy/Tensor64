"""Validate issue27 warm lookup and two-owner transfer controls."""
from collections import deque
from functools import partial

import q8_pipe_log as pipe
import sc64_crossing_log as cross
from sc64_trace import MASK

PLAN = ("ISSUE,PLAN,passes=4,cases=60,reps=16,blocks=8,iterations=1024,"
        "bytes=27648,slots=288,valid=282,guard=2048")
END = "ISSUE,END,mode=image_c,cases=60,skips=0,errors=0"
FALLBACK = "ISSUE,END,mode=fallback,cases=44,skips=16,errors=0"
WIDTH = 27648
REPS = 16
DIGEST = 0xf08404f9
LEFT = (14336, 1024, 14848, 1536)
read = partial(cross.read, prefix="ISSUE")


def plans():
    """The two inner passes reverse the order and use the second address pair."""
    for run in range(4):
        inner = run in (1, 2)
        base = 0x10200000 if inner else 0x10100000
        rows = [(0,"alu",0,0,0,0,288,8)]
        for shape, (slot, offset) in enumerate(((17,16384),(113,-20480),(208,-13312)), 1):
            for kind in ("direct","table"):
                rows.append((shape,kind,base+offset,0,WIDTH,0,slot+int(inner),8))
        for shape, left in enumerate(LEFT, 4):
            blocks = min(7, max(1, (left*8+WIDTH//2)//WIDTH))
            for kind in ("inline","sync"):
                rows.append((shape,kind,base+16384,base+0x28000,left,WIDTH-left,
                             288,blocks if kind=="inline" else 8))
        if inner:
            rows.reverse()
        for j,(shape,arm,a,b,n,m,slot,k) in enumerate(rows):
            yield {"id":run*15+j, "pass":run, "shape":shape, "arm":arm,
                   "cart0":a, "cart1":b, "dram":0x620000 if inner else 0x600000,
                   "bytes0":n, "bytes1":m, "slot":slot, "first":k}


def verify(lines):
    rows = deque(lines)
    if not rows or rows.popleft() != PLAN:
        raise ValueError("wrong ISSUE plan")
    image, vi, mode, supported = cross.image_and_display(rows, "ISSUE")
    cases, skipped = [], []
    for plan in plans():
        arm = read(rows, "CASE", "id pass shape arm cart0 cart1 dram bytes0 bytes1 slot first")
        if arm != plan:
            raise ValueError(f"wrong ISSUE shape or order at {plan['id']}")
        i = arm["id"]
        if not supported and arm["shape"] in (2,3):
            if read(rows, "SKIP", "id reason") != dict(id=i, reason="boot_timing"):
                raise ValueError("required boot skip absent")
            skipped.append(i)
            continue
        samples = []
        for rep in range(REPS):
            stamp = read(rows,"TIME","id rep lo hi count digest ok")
            elapsed = (stamp["hi"]-stamp["lo"]) & MASK
            if ((stamp["id"],stamp["rep"],stamp["count"],stamp["ok"],stamp["digest"])
                    != (i,rep,elapsed,1,DIGEST) or not 0 < elapsed < 2**31):
                raise ValueError(f"bad work, timing or sample at {i}/{rep}")
            if samples and ((stamp["lo"]-samples[-1]["hi"]) & MASK) >= 2**31:
                raise ValueError("overlapping ISSUE repetitions")
            samples.append(stamp)
        check = read(rows,"CHECK","id words bad before after ok")
        words = (arm["bytes0"]+arm["bytes1"])*REPS//4
        if check != dict(id=i,words=words,bad=0,before=0,after=0,ok=1):
            raise ValueError(f"failed PI data or guards at {i}")
        profile = read(rows,"PROFILE","id boot data restored fast_on fast_end fast_off ok")
        pipe.check_profile({**profile,"pass":profile["id"],"mode":mode},image,i)
        cases.append(dict(arm=arm,samples=samples,check=check,profile=profile))
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("bad ISSUE terminal or extra rows")
    return dict(mode=mode,image=image,view=vi,cases=cases,skipped=skipped,
                terminal=terminal,timing_usable=supported,
                units="Count, one bracket per eight-block repetition")

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22

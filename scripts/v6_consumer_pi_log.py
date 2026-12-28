"""Compare identical V6 consumer operations with and without a preceding PI LEN."""
from collections import deque
from functools import partial

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from v6_consumer_log import dimensions, read as parse

BOOT = "V6P,BOOT,build=v6pi27,memory=8388608"
PLAN = ("V6P,PLAN,shapes=gate4/dn4/dn6/head6,arms=iaai,cases=16,"
        "cart=0x10081000,dram=0x00600040,guard=64")
END = "V6P,END,mode=image_c,cases=16,errors=0"
FALLBACK = END.replace("image_c","fallback")
SHAPES = dict(gate4=(28416,0xeec50e45),dn4=(18944,0x0e5bbbc5),
              dn6=(26880,0xc3364945),head6=(65536,0xa8d71dc5))
IDLE = 0x972a1dc5
read = partial(parse,prefix="V6P")


def observed(c,p,diagnostic=False):
    total = c["issue"] + c["work"] + c["tail"]
    c["unassigned"] = c["total"]-total
    if (not 0<total<=c["total"]<2**31 or c["unassigned"]>int(diagnostic)
            or not min(c["issue"],c["tail"],c["act"],c["drain"])
            or c["act"]+c["drain"]>=c["work"] or p["id"]!=c["id"]):
        raise ValueError("wrong consumer accounting or identity")
    busy = (p["first"] | p["last"]) & 3
    if ((p["first"]|p["last"]|p["final"]) & 4 or p["final"]&3 or p["busy"]!=int(bool(busy))):
        raise ValueError("PI failure or incomplete drain")
    if not c["bytes"]:
        if any(p[k] for k in ("len","end","busy","busy_lo","idle_hi")):
            raise ValueError("activity in idle control")
        return
    if not (0<p["len"]<=p["end"]<=c["issue"] and p["end"]<=p["idle_hi"]<=total
            and p["busy_lo"]<p["idle_hi"]):
        raise ValueError("missing or unordered PI interval")
    end = c["issue"]+c["work"]
    if p["first"]&3:
        if p["busy_lo"]<p["end"] or p["idle_hi"]<end:
            raise ValueError("invalid PI completion after busy observation")
    elif p["busy_lo"] or p["idle_hi"]>c["issue"] or p["last"]&3:
        raise ValueError("unexpected later PI owner")
    if (p["last"]&3 and p["busy_lo"]<end or not p["last"]&3 and p["busy_lo"]>c["issue"]):
        raise ValueError("terminal service bracket contradicts consumer")


def verify(lines, *, diagnostic=False):
    rows = deque(lines)
    if len(rows)<2 or rows.popleft()!=BOOT or rows.popleft()!=PLAN:
        raise ValueError("wrong v6pi27 build or geometry")
    image,mode,supported = image_profile(rows,"V6P")
    preparation, profiles, cases = {}, {}, []
    for j,(name,(size,digest)) in enumerate(SHAPES.items()):
        prep,case,check = dimensions(name)
        del prep["matrices"]
        row = read(rows,"PREP","shape rows cols native packed repack act setup")
        if not prep.items() <= row.items() or not all(0<row[k]<2**31 for k in ("repack","act","setup")):
            raise ValueError("invalid packet or preparation")
        preparation[name] = row
        p = read(rows,"PROFILE","shape mode boot data restored fast_on fast_end fast_off enter leave ok")
        if p["shape"]!=name or not 0 < min(p["enter"],p["leave"]) <= max(p["enter"],p["leave"]) < 2**31:
            raise ValueError("wrong profile order")
        check_profile(dict(p,**{"pass":j}),image,j)
        profiles[name] = p
        for arm in "iaai":
            i = len(cases)
            count = size if arm=="a" else 0
            c = read(rows,"CASE","id shape arm tiles bytes in out issue work act drain tail total")
            if not dict(case,id=i,arm=arm,bytes=count).items() <= c.items():
                raise ValueError("wrong arm, geometry or order")
            c["pi"] = read(rows,"PI","id len end first last final busy busy_lo idle_hi")
            observed(c,c["pi"],diagnostic)
            q = read(rows,"CHECK","id raw logits guards words bad before after digest ok")
            expected = dict(check,id=i,words=16384,bad=0,before=0,after=0,digest=digest if count else IDLE)
            del expected["errors"]
            if q != expected:
                raise ValueError("data, oracle, guard or poison failed")
            cases.append(c)
    terminal = END if supported else FALLBACK
    if list(rows)!=[terminal]:
        raise ValueError("unmatched consumer PI terminal")
    return dict(boot=BOOT,mode=mode,image=image,preparation=preparation,profiles=profiles,
                cases=cases,terminal=terminal,timing_usable=supported and not diagnostic,units="Count")


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24

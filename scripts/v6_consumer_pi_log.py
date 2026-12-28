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
COUNT_BOOT = BOOT.replace("v6pi27","v6cnt27")
COUNT_ARMS = "iaaiaiia"
COUNT_PLAN = PLAN.replace("arms=iaai,cases=16",f"arms={COUNT_ARMS},cases=32")
COUNT_END = END.replace("cases=16","cases=32")
COUNT_FALLBACK = COUNT_END.replace("image_c","fallback")
SHAPES = dict(gate4=(28416,0xeec50e45),dn4=(18944,0x0e5bbbc5),
              dn6=(26880,0xc3364945),head6=(65536,0xa8d71dc5))
IDLE = 0x972a1dc5
read = partial(parse,prefix="V6P")


def observed(c,p,diagnostic=False):
    total = c["issue"] + c["work"] + c["tail"]
    c["unassigned"] = c["total"]-total
    if (not 0<total<=c["total"]<2**31 or c["unassigned"]>int(diagnostic)
            or not min(c["issue"],c["tail"],c["act"],c["drain"])
            or c["act"]+c["drain"]>=c["work"]):
        raise ValueError("wrong consumer accounting or identity")
    check_pi(c,p,total,len_end="end")


def check_pi(c,p,total,*,len_end):
    """Validate the PI service bounds against the same issue and work clock."""
    if p["id"] != c["id"]:
        raise ValueError("wrong consumer PI identity")
    busy = (p["first"] | p["last"]) & 3
    if ((p["first"]|p["last"]|p["final"]) & 4 or p["final"]&3 or p["busy"]!=int(bool(busy))):
        raise ValueError("PI failure or incomplete drain")
    if not c["bytes"]:
        if any(p[k] for k in ("len",len_end,"busy","busy_lo","idle_hi")):
            raise ValueError("activity in idle control")
        return
    if not (0<p["len"]<=p[len_end]<=c["issue"] and p[len_end]<=p["idle_hi"]<=total
            and p["busy_lo"]<p["idle_hi"]):
        raise ValueError("missing or unordered PI interval")
    end = c["issue"]+c["work"]
    if p["first"]&3:
        if p["busy_lo"]<p[len_end] or p["idle_hi"]<end:
            raise ValueError("invalid PI completion after busy observation")
    elif p["busy_lo"] or p["idle_hi"]>c["issue"] or p["last"]&3:
        raise ValueError("unexpected later PI owner")
    if (p["last"]&3 and p["busy_lo"]<end or not p["last"]&3 and p["busy_lo"]>c["issue"]):
        raise ValueError("terminal service bracket contradicts consumer")


def stamp(rows, c):
    """Recompute the full partition in host arithmetic, including a Count wrap."""
    names = "id start work_start tail_start end"
    raw = rows[0] if rows else ""
    r = read(rows, "STAMP", names)
    if r["id"] != c["id"] or raw != "V6P,STAMP," + ",".join(
            f"{key}={r[key]}" for key in names.split()):
        raise ValueError("wrong Count stamp identity or format")
    for key,left,right in (("issue","start","work_start"),("work","work_start","tail_start"),
                           ("tail","tail_start","end"),("total","start","end")):
        if (r[right]-r[left]) % 2**32 != c[key]:
            raise ValueError(f"guest {key} disagrees with raw Count")
    return r


def microcheck(rows):
    raw = rows[0] if rows else ""
    cpu = read(rows,"COUNT_CPU","prid")
    if raw != f"V6P,COUNT_CPU,prid=0x{cpu['prid']:08x}":
        raise ValueError("invalid Count PRId")
    probes = []
    for nops in (0,1,2,4):
        p = read(rows,"COUNT","nops samples minus1 equal plus1 other")
        if (p["nops"] != nops or p["samples"] != 128 or
                sum(p[k] for k in ("minus1","equal","plus1","other")) != 128):
            raise ValueError("invalid Count microcheck")
        probes.append(p)
    return dict(count_cpu=cpu, count=probes)


def verify(lines, *, diagnostic=False, count_probe=False):
    if count_probe and diagnostic:
        raise ValueError("accounting diagnosis is limited to v6pi27")
    boot,plan,arms = (COUNT_BOOT,COUNT_PLAN,COUNT_ARMS) if count_probe else (BOOT,PLAN,"iaai")
    rows = deque(lines)
    if len(rows)<2 or rows.popleft()!=boot or rows.popleft()!=plan:
        raise ValueError("wrong v6cnt27 build or geometry" if count_probe else "wrong v6pi27 build or geometry")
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
        for arm in arms:
            i = len(cases)
            count = size if arm=="a" else 0
            names = "id shape arm tiles bytes in out issue work act drain tail total"
            c = read(rows,"CASE",names + (" warm" if count_probe else ""))
            if not dict(case,id=i,arm=arm,bytes=count).items() <= c.items():
                raise ValueError("wrong arm, geometry or order")
            if count_probe:
                if c["warm"] != int(i % 8 == 0):
                    raise ValueError("wrong first-case warmup")
                c["stamp"] = stamp(rows, c)
            c["pi"] = read(rows,"PI","id len end first last final busy busy_lo idle_hi")
            observed(c,c["pi"],diagnostic)
            q = read(rows,"CHECK","id raw logits guards words bad before after digest ok")
            expected = dict(check,id=i,words=16384,bad=0,before=0,after=0,digest=digest if count else IDLE)
            del expected["errors"]
            if q != expected:
                raise ValueError("data, oracle, guard or poison failed")
            cases.append(c)
    extra = microcheck(rows) if count_probe else {}
    terminal = (COUNT_END if supported else COUNT_FALLBACK) if count_probe else (END if supported else FALLBACK)
    if list(rows)!=[terminal]:
        raise ValueError("unmatched consumer PI terminal")
    return dict(boot=boot,mode=mode,image=image,preparation=preparation,profiles=profiles,
                cases=cases,terminal=terminal,timing_usable=supported and not diagnostic,units="Count",**extra)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24

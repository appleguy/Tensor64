"""V6D Q4 body scale decoder. Whole and selective paths must both be exact."""
from collections import deque

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from sc64_trace import fields, uint
from v6_consumer_log import dimensions
from v6_consumer_pi_log import check_pi
from v6_signed_pi_log import POINTS


END = "V6D,END,mode=image_c,cases=24,errors=0,restored=1"
FALLBACK = END.replace("image_c","fallback")
# Tile ordinal = slab*8 + row//8. Positive subnormals are the d plane only.
BANDS = {"q2b10":(2,0x010100), "k10b1":(8,0x030101), "o":(0,0)}
ORDER = ("wi","si","sa","wa","wa","sa","si","wi")
PREP, LAYOUT, ORACLE = dimensions("gate4")
PLAN = dict(shapes="/".join(BANDS),arms="/".join(ORDER),bank="d",bytes=PREP["packed"],
            cart=0x10081000,dram=0x00600040)
STRINGS = {"mode","build","shapes","arms","shape","bank","arm","scale"}


def read(rows, tag, keys):
    parts = rows.popleft().split(",") if rows else []
    values = fields(parts[2:])
    if parts[:2]!=["V6D",tag] or values.keys()!=set(keys.split()):
        raise ValueError(f"missing or invalid V6D {tag}")
    return {k:v if k in STRINGS else uint(v,32) for k,v in values.items()}


def sample(rows, i, shape, scale, arm, warm):
    n = PLAN["bytes"] if arm=="a" else 0
    c = read(rows,"CASE","id shape scale bank arm warm tiles bytes issue work tail total")
    identity = dict(id=i,shape=shape,scale=scale,bank="d",arm=arm,warm=warm,tiles=LAYOUT["tiles"],bytes=n)
    if not identity.items() <= c.items():
        raise ValueError(f"wrong V6D arm or packet geometry at {i}")
    s = read(rows,"STAMP","id "+" ".join(POINTS))
    elapsed = [(s[k]-s["start"]) % 2**32 for k in POINTS]
    if s["id"]!=i or elapsed[-1]>=2**31 or any(x>=y for x,y in zip(elapsed,elapsed[1:])):
        raise ValueError(f"wrong V6D stamp order at {i}")
    _,start,prime,tail,sp,done,end = elapsed
    if (c["issue"],c["work"],c["tail"],c["total"]) != (start,done-start,end-done,end):
        raise ValueError(f"V6D interval disagrees with raw stamps at {i}")
    c.update(stamp=s,prime=prime-start,body=tail-prime,drain=sp-tail,epilogue=done-sp)
    pi = read(rows,"PI","id len len_end first last final busy busy_lo idle_hi")
    check_pi(c,pi,end,len_end="len_end")
    if not pi["last"]&3 and pi["last"]!=pi["final"]:
        raise ValueError(f"wrong V6D terminal status at {i}")
    check = read(rows,"CHECK","id raw logits raw_bad logit_bad guard_bad dmem_bad input_bad pi_bad ok")
    if check!=dict(id=i,raw=ORACLE["raw"],logits=ORACLE["logits"],raw_bad=0,logit_bad=0,
                   guard_bad=0,dmem_bad=0,input_bad=0,pi_bad=0,ok=1):
        raise ValueError(f"V6D data, guards or oracle failed at {i}")
    return dict(c,pi=pi,check=check)


def verify(lines):
    rows = deque(lines)
    image,mode,supported = image_profile(rows,"V6D")
    boot = read(rows,"BOOT","build memory schema cases")
    if boot!=dict(build="v6body27",memory=8388608,schema=1,cases=len(BANDS)*len(ORDER)):
        raise ValueError("wrong V6D build or shape count")
    plan = read(rows,"PLAN","shapes arms bank bytes cart dram")
    if plan!=PLAN:
        raise ValueError("wrong V6D plan")
    preparation,bands,profiles,cases = {},{},[],[]
    for shape,(exceptions,mask) in BANDS.items():
        p = read(rows,"PREP","shape repack act setup")
        if p["shape"]!=shape or any(not 0<p[k]<2**31 for k in ("repack","act","setup")):
            raise ValueError(f"invalid V6D preparation for {shape}")
        preparation[shape] = p
        band = read(rows,"BAND","shape exceptions mask")
        if band!=dict(shape=shape,exceptions=exceptions,mask=mask):
            raise ValueError(f"wrong V6D exceptions or tile mask for {shape}")
        bands[shape] = band
        for j,(scale,arm) in enumerate(ORDER):
            i = len(cases)
            profile = read(rows,"PROFILE","id mode boot data restored fast_on fast_end fast_off window ok")
            check_profile(dict(profile,**{"pass":i}),image,i)
            c = sample(rows,i,shape,scale,arm,int(j>0))
            if profile["id"]!=i or not c["total"]<profile["window"]<2**31:
                raise ValueError(f"wrong V6D profile or timing window at {i}")
            profiles.append(profile)
            cases.append(c)
    terminal = END if supported else FALLBACK
    if list(rows)!=[terminal]:
        raise ValueError("incomplete or extra V6D results")
    return dict(boot=boot,mode=mode,image=image,plan=plan,preparation=preparation,bands=bands,
                profiles=profiles,cases=cases,terminal=terminal,timing_usable=supported,units="Count")


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.42

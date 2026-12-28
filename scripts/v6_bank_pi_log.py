"""Decode the mirrored V6B resident consumer with a concurrent next-packet PI."""
from collections import deque

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from sc64_trace import fields, uint
from v6_consumer_log import dimensions
from v6_consumer_pi_log import check_pi


END = "V6B,END,mode=image_c,cases=56,errors=0,restored=1"
FALLBACK = END.replace("image_c","fallback")
Q4 = "si sa da di di da sa si da di si sa sa si di da".split()
Q6 = "si sa sa si sa si si sa".split()
ORDERS = dict(gate4=Q4,up4=Q4,dn4=Q4,dn6=Q6)
POINTS = "start work_start prime_end tail_start work_end end".split()


def read(rows, tag, keys):
    row = rows.popleft().split(",") if rows else []
    data = fields(row[2:])
    if row[:2] != ["V6B",tag] or set(data) != set(keys.split()):
        raise ValueError(f"missing or malformed V6B {tag}")
    return {k:v if k in ("mode","build","shape","bank","arm") else uint(v,32)
            for k,v in data.items()}


def stamps(rows, c):
    """Rebuild every interval from the same raw snapshots across Count wrap."""
    s = read(rows,"STAMP","id "+" ".join(POINTS))
    ticks = [(s[k]-s["start"]) % 2**32 for k in POINTS]
    if (s["id"] != c["id"] or not 0 < ticks[-1] < 2**31
            or any(a >= b for a,b in zip(ticks,ticks[1:]))):
        raise ValueError("wrong V6B Count stamp identity or ordering")
    _,work,prime,tail,done,end = ticks
    if (c["issue"],c["work"],c["tail"],c["total"]) != (work,done-work,end-done,end):
        raise ValueError("V6B stages disagree with raw Count")
    # These outer partitions include the call and return of sweep(). The
    # consumer drain is inside work. CASE.tail is the separate PI join.
    c.update(prime=prime-work,body=tail-prime,drain=done-tail,stamp=s)


def profile(rows, image, i):
    p = read(rows,"PROFILE","id mode boot data restored fast_on fast_end fast_off window ok")
    if p["id"] != i or not 0 < p["window"] < 2**31:
        raise ValueError(f"invalid V6B profile at {i}")
    check_profile(dict(p,**{"pass":i}),image,i)
    return p


def sample(rows, i, shape, bank, arm, warm):
    # Gate and up have identical dimensions and independent payloads.
    prep,layout,check = dimensions("gate4" if shape=="up4" else shape)
    size = prep["packed"] if arm=="a" else 0
    c = read(rows,"CASE","id shape bank arm warm tiles bytes issue work tail total")
    expected = dict(id=i,shape=shape,bank=bank,arm=arm,warm=warm,tiles=layout["tiles"],bytes=size)
    if not expected.items() <= c.items():
        raise ValueError(f"wrong V6B consumer, arm order or geometry at {i}")
    stamps(rows,c)
    c["pi"] = read(rows,"PI","id len len_end first last final busy busy_lo idle_hi")
    check_pi(c,c["pi"],c["total"],len_end="len_end")
    # With an idle post-work observation the guest reuses it as final.
    if not c["pi"]["last"] & 3 and c["pi"]["last"] != c["pi"]["final"]:
        raise ValueError("V6B final status differs from the first idle observation")
    q = read(rows,"CHECK","id raw logits raw_bad logit_bad guard_bad dmem_bad input_bad pi_bad ok")
    if q != dict(id=i,raw=check["raw"],logits=check["logits"],raw_bad=0,logit_bad=0,
                 guard_bad=0,dmem_bad=0,input_bad=0,pi_bad=0,ok=1):
        raise ValueError(f"V6B oracle, packet or guard failed at {i}")
    c["check"] = q
    return c


def verify(lines):
    rows = deque(lines)
    image,mode,supported = image_profile(rows,"V6B")
    boot = read(rows,"BOOT","build memory schema cases")
    if boot != dict(build="v6bank27",memory=8388608,schema=1,cases=56):
        raise ValueError("wrong V6B build or geometry")
    preparation, profiles, cases = {}, [], []
    for shape,order in ORDERS.items():
        prep = read(rows,"PREP","shape repack act setup")
        if prep["shape"] != shape or not all(0 < prep[k] < 2**31 for k in ("repack","act","setup")):
            raise ValueError("wrong V6B preparation or shape order")
        preparation[shape] = prep
        for j,(bank,arm) in enumerate(order):
            i = len(cases)
            p = profile(rows,image,i)
            c = sample(rows,i,shape,bank,arm,int(j!=0))
            if p["window"] <= c["total"]:
                raise ValueError(f"V6B profile does not enclose case {i}")
            profiles.append(p)
            cases.append(c)
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra V6B results")
    return dict(boot=boot,mode=mode,image=image,preparation=preparation,profiles=profiles,cases=cases,
                terminal=terminal,timing_usable=supported,units="Count")


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.35

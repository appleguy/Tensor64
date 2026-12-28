"""Validate the V6H equal-row Q6 readout and isolated final partial band."""
from collections import deque
from functools import partial

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile, read as parse
from sc64_trace import fields, uint


ORDER = "abbabaabtt"
END = "V6H,END,mode=image_c,cases=10,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
PAGE, CAP, ROW = 131072, 65536, 630
DRAM = 0x00600040
CART = 0x100a0000
ARMS = {"a":(13,128), "b":(16,104), "t":(1,72)}
PROFILE = "mode boot data restored fast_on fast_end fast_off ok"
read = partial(parse, prefix="V6H")


def layout(arm, b):
    """Exact 8-row triples of 1,680 B packets. Slot 307 uses the odd bank."""
    size = ARMS[arm][1]*ROW
    if arm == "a":
        source = CART+b*size
    elif arm == "b":
        source = CART+8*PAGE+b//2*PAGE+(b%2)*size
    else:
        source = CART+16*PAGE+104*ROW
    dest = DRAM+((307 if arm == "t" else b)%2)*PAGE
    off, parts = 0, []
    while off < size:
        length = min(CAP, PAGE-(source+off)%PAGE, size-off)
        parts.append(length)
        off += length
    return dict(b=b, src=source, dst=dest, bytes=size, cmds=len(parts), len0=parts[0], pre=int(b>0))


def band(rows, i, expected):
    r = read(rows,"BAND","id b src dst bytes cmds len0 pre join work act drain select wait0 sync")
    if (not dict(expected,id=i).items() <= r.items() or not 0 < r["wait0"] <= r["join"]
            or not min(r["select"],r["act"],r["drain"]) or r["act"]+r["drain"] >= r["work"]):
        raise ValueError(f"invalid V6H band timing, parity or geometry at {i}")
    # sync covers opens AND joins after the first fragment, including any
    # extra cut at a cartridge page. The first join is already in wait0.
    if r["cmds"] == 1:
        if r["sync"] or r["join"] != r["wait0"]:
            raise ValueError("unexpected synchronous remainder")
    elif not 0 < r["join"]-r["wait0"] < r["sync"]:
        raise ValueError("invalid split remainder")
    return r


def sample(rows, i, arm):
    nb, width = ARMS[arm]
    plan = [layout(arm,b) for b in range(nb)]
    c = read(rows,"CASE","id arm rows bands bytes cmds prep pi_open pi_join work act drain select total start end")
    expected = dict(id=i,arm=arm,rows=nb*width,bands=nb,bytes=nb*width*ROW,cmds=sum(p["cmds"] for p in plan))
    if (not expected.items() <= c.items() or not 0 < c["total"] < 2**31
            or (c["end"]-c["start"]) % 2**32 != c["total"]):
        raise ValueError(f"wrong V6H shape, order or raw endpoint at {i}")
    costs = [c[k] for k in ("prep","pi_open","pi_join","work","select")]
    if min(costs) == 0 or sum(costs)>c["total"] or c["act"]+c["drain"]>=c["work"]:
        raise ValueError(f"invalid V6H stage accounting at {i}")
    c["residual"] = c["total"]-sum(costs)
    samples = [band(rows,i,p) for p in plan if p["b"] in (0,1,nb-1)]
    for key in ("join","work","act","drain","select"):
        observed = sum(p[key] for p in samples)
        value = c["pi_join" if key=="join" else key]
        if observed > value or (nb==1 and observed != value):
            raise ValueError(f"V6H sampled {key} exceeds the measured band budget at {i}")
    extra_open = sum(p["sync"]-p["join"]+p["wait0"] for p in samples)
    if extra_open >= c["pi_open"]:
        raise ValueError(f"V6H sampled reopens exhaust the issue budget at {i}")
    c["samples"] = samples
    argmax, bits = (31977,0x44aa8291) if arm=="t" else (1056,0x44ee40c5)
    check = read(rows,"CHECK","id raw_bad logit_bad guard_bad len_bad argmax logit_bits ok")
    if check != dict(id=i,raw_bad=0,logit_bad=0,guard_bad=0,len_bad=0,argmax=argmax,logit_bits=bits,ok=1):
        raise ValueError(f"failed V6H oracle, DMA or parity guard at {i}")
    c["check"] = check
    return c


def window(rows, image, scope, i):
    """Check a single bracketing arm/restore, before its oracle or byte check."""
    row = rows.popleft().split(",") if rows else []
    data = fields(row[2:])
    if (row[:2] != ["V6H", "PROFILE"] or data.get("scope") != scope
            or set(data) != set(PROFILE.split()) | {"scope","id","window"}):
        raise ValueError(f"missing or malformed V6H {scope} profile at {i}")
    p = {k:v if k in ("scope","mode") else uint(v,32) for k,v in data.items()}
    if p["id"] != i or not 0 < p["window"] < 2**31:
        raise ValueError(f"wrong V6H {scope} profile id or duration at {i}")
    check_profile(dict(p,**{"pass":i}),image,i)
    return p


def verify(lines, *, bounded=False):
    rows = deque(lines)
    image,mode,supported = image_profile(rows,"V6H")
    head = read(rows,"HEAD","schema rows tail_rows cart dram0 dram1 boot fast")
    if head != dict(schema=2 if bounded else 1,rows=1664,tail_rows=72,cart=CART,dram0=DRAM,
                    dram1=DRAM+PAGE,boot=image["boot"],fast=image["tuned" if supported else "boot"]):
        raise ValueError("wrong V6H geometry or PI profile")
    if bounded:
        profiles, cases = [], []
        for i,arm in enumerate(ORDER):
            p = window(rows,image,"case",i)
            c = sample(rows,i,arm)
            if p["window"] <= c["total"]:
                raise ValueError(f"V6H profile does not enclose case {i}")
            profiles.append(p)
            cases.append(c)
        # The guest traverses each source once, in A13, B16, tail order.
        profiles.extend(window(rows,image,"transport",i)
                        for i in range(sum(ARMS[a][0] for a in "abt")))
        receipt = dict(profiles=profiles)
    else:
        profile = read(rows,"PROFILE",PROFILE)
        check_profile(dict(profile,**{"pass":0}),image,0)
        cases = [sample(rows,i,arm) for i,arm in enumerate(ORDER)]
        receipt = dict(profile=profile)
    transport = read(rows,"TRANSPORT","bytes bad")
    if transport != dict(bytes=(2*1664+72)*ROW,bad=0):
        raise ValueError("V6H transport check failed")
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("missing or extra V6H results")
    return dict(mode=mode,image=image,head=head,transport=transport,cases=cases,
                terminal=terminal,timing_usable=supported,units="Count",**receipt)


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.16/.22

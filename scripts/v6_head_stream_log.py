"""Validate the V6H equal-row Q6 readout and isolated final partial band."""
from collections import deque

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from sc64_trace import fields, uint


ORDER = "abbabaabtt"
END = "V6H,END,mode=image_c,cases=10,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
SCALES_END = END.replace("cases=10", "cases=20")
SCALES_FALLBACK = SCALES_END.replace("image_c", "fallback")
DUAL_END = END.replace("cases=10", "cases=16")
DUAL_FALLBACK = DUAL_END.replace("image_c", "fallback")
PAGE, CAP, ROW = 131072, 65536, 630
TILE, GUARD = 1680, 64
DRAM = 0x00600040
CART = 0x100a0000
ARMS = {"a":(13,128), "b":(16,104), "t":(1,72), "c":(1,104)}
PROFILE = "mode boot data restored fast_on fast_end fast_off ok"


def read(rows, tag, keys):
    row = rows.popleft().split(",") if rows else []
    data = fields(row[2:])
    if row[:2] != ["V6H",tag] or set(data) != set(keys.split()):
        raise ValueError(f"missing or malformed V6H {tag}")
    return {k:v if k in ("arm","mode","scope","policy","sp") else uint(v,32) for k,v in data.items()}


def layout(arm, b):
    """Exact 8-row triples of 1,680 B packets. Slot 307 uses the odd bank."""
    size = ARMS[arm][1]*ROW
    if arm == "a":
        source = CART+b*size
    elif arm in ("b","c"):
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


def sp_timing(rows, case):
    p = read(rows,"SP","id seed wait drain wait_valid running")
    guard = read(rows,"GUARD","id bad")
    dual = case["sp"] == "dual"
    # Seed includes the first activation, and the drain repeats CASE.drain.
    # The single-bank path emits no separate join timing.
    if (p["id"] != case["id"] or p["drain"] != case["drain"] or not p["seed"]
            or p["seed"] + p["wait"] + p["drain"] >= case["work"]
            or p["wait_valid"] != dual or bool(p["wait"]) != dual):
        raise ValueError("invalid V6H SP timing or wait attribution")
    # Per band: n-1 next weights, n-1 previous outputs, two later
    # activations. The final output is read only after observing HALT.
    max_running = 2 * (case["bytes"] // TILE) if dual else 0
    if p["running"] > max_running or guard != dict(id=case["id"],bad=0):
        raise ValueError("invalid V6H SP DMA observation count or DMEM guard")
    case.update(sp_time=p,guard=guard)


def sample(rows, i, arm, policy=None, sp=None):
    nb, width = ARMS[arm]
    plan = [layout(arm,b) for b in range(nb)]
    keys = "id arm rows bands bytes cmds prep pi_open pi_join work act drain select total start end"
    c = read(rows,"CASE",keys + (" policy" if policy else "") + (" sp" if sp else ""))
    expected = dict(id=i,arm=arm,rows=nb*width,bands=nb,bytes=nb*width*ROW,cmds=sum(p["cmds"] for p in plan))
    if policy:
        expected["policy"] = policy
    if sp:
        expected["sp"] = sp
    if (not expected.items() <= c.items() or not 0 < c["total"] < 2**31
            or (c["end"]-c["start"]) % 2**32 != c["total"]):
        raise ValueError(f"wrong V6H shape, order or raw endpoint at {i}")
    costs = [c[k] for k in ("prep","pi_open","pi_join","work","select")]
    if min(costs) == 0 or sum(costs)>c["total"] or c["act"]+c["drain"]>=c["work"]:
        raise ValueError(f"invalid V6H stage accounting at {i}")
    c["residual"] = c["total"]-sum(costs)
    if policy:
        cache = read(rows,"CACHE","id lines cache_count")
        # A band is invalidated exactly once, before its first PI fragment.
        lines = c["bytes"] // (TILE if policy == "scales" else 16)
        if (cache["id"],cache["lines"]) != (i,lines) or not 0 < cache["cache_count"] < c["pi_open"]:
            raise ValueError(f"invalid V6H cache lines or issue subset at {i}")
        c["cache"] = cache
    if sp:
        sp_timing(rows,c)
    samples = [band(rows,i,p) for p in plan if p["b"] in (0,1,nb-1)]
    for key in ("join","work","act","drain","select"):
        observed = sum(p[key] for p in samples)
        value = c["pi_join" if key=="join" else key]
        if observed > value or (nb==1 and observed != value):
            raise ValueError(f"V6H sampled {key} exceeds the measured band budget at {i}")
    extra_open = sum(p["sync"]-p["join"]+p["wait0"] for p in samples)
    if extra_open + (cache["cache_count"] if policy else 0) >= c["pi_open"]:
        raise ValueError(f"V6H sampled reopens exhaust the issue budget at {i}")
    c["samples"] = samples
    argmax, bits = {"t":(31977,0x44aa8291), "c":(88,0x44950cfa)}.get(arm,(1056,0x44ee40c5))
    check = read(rows,"CHECK","id raw_bad logit_bad guard_bad len_bad argmax logit_bits ok")
    if check != dict(id=i,raw_bad=0,logit_bad=0,guard_bad=0,len_bad=0,argmax=argmax,logit_bits=bits,ok=1):
        raise ValueError(f"failed V6H oracle, DMA or parity guard at {i}")
    c["check"] = check
    return c


def window(rows, image, scope, i):
    """Check a single bracketing arm/restore, before its oracle or byte check."""
    p = read(rows,"PROFILE",PROFILE + " scope id window")
    if (p["scope"],p["id"]) != (scope,i) or not 0 < p["window"] < 2**31:
        raise ValueError(f"wrong V6H {scope} profile id or duration at {i}")
    check_profile(dict(p,**{"pass":i}),image,i)
    return p


def verify(lines, *, bounded=False, scales=False, dual=False):
    rows = deque(lines)
    image,mode,supported = image_profile(rows,"V6H")
    head = read(rows,"HEAD","schema rows tail_rows cart dram0 dram1 boot fast")
    schema = 4 if dual else 3 if scales else 2 if bounded else 1
    if head != dict(schema=schema,rows=1664,tail_rows=72,cart=CART,dram0=DRAM,
                    dram1=DRAM+PAGE,boot=image["boot"],fast=image["tuned" if supported else "boot"]):
        raise ValueError("wrong V6H geometry or PI profile")
    receipt = {}
    if dual:
        init = read(rows,"INIT","setup guard")
        if not all(0 < t < 2**31 for t in init.values()):
            raise ValueError("invalid V6H SP initialization cost")
        receipt["init"] = init
    if schema >= 3:
        claim = read(rows,"CLAIM","start end count bytes")
        if (claim["bytes"] != 2*(128*ROW+2*GUARD) or not 0 < claim["count"] < 2**31
                or (claim["end"]-claim["start"]) % 2**32 != claim["count"]):
            raise ValueError("invalid V6H one-time cache claim")
        receipt["claim"] = claim
    if dual:
        order = [(arm,"scales","single" if sp=="s" else "dual")
                 for arm,sp in zip("bbbbbbbbttttcccc","sddsdssdsddssdds")]
    elif scales:
        order = [(arm,("whole","scales")[(i+j)%2],None) for i,arm in enumerate(ORDER) for j in (0,1)]
    else:
        order = [(arm,None,None) for arm in ORDER]
    if schema >= 2:
        profiles, cases = [], []
        for i,(arm,policy,sp) in enumerate(order):
            p = window(rows,image,"case",i)
            c = sample(rows,i,arm,policy,sp)
            if p["window"] <= c["total"]:
                raise ValueError(f"V6H profile does not enclose case {i}")
            profiles.append(p)
            cases.append(c)
        # The guest traverses each source once, in A13, B16, tail order.
        profiles.extend(window(rows,image,"transport",i)
                        for i in range(sum(ARMS[a][0] for a in "abt")))
        receipt["profiles"] = profiles
    else:
        profile = read(rows,"PROFILE",PROFILE)
        check_profile(dict(profile,**{"pass":0}),image,0)
        cases = [sample(rows,i,arm) for i,arm in enumerate(ORDER)]
        receipt["profile"] = profile
    transport = read(rows,"TRANSPORT","bytes bad")
    if transport != dict(bytes=(2*1664+72)*ROW,bad=0):
        raise ValueError("V6H transport check failed")
    if schema >= 3:
        alias = read(rows,"ALIAS","tiles changed bad")
        if (alias["tiles"] != transport["bytes"]//TILE or alias["bad"]
                or not 0 < alias["changed"] <= alias["tiles"]):
            raise ValueError("failed or vacuous V6H scale alias check")
        receipt["alias"] = alias
    if dual:
        terminal = DUAL_END if supported else DUAL_FALLBACK
    elif scales:
        terminal = SCALES_END if supported else SCALES_FALLBACK
    else:
        terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("missing or extra V6H results")
    return dict(mode=mode,image=image,head=head,transport=transport,cases=cases,
                terminal=terminal,timing_usable=supported,units="Count",**receipt)


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.16/.22/.23/.30

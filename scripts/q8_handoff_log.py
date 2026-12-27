"""Check the Image C transition from attention prefetch to gated expert reads.

The list is never reset at the transition. Before demand, HEAD must show all
eight and idle. Thereafter _case independently reconstructs every publication,
whole-band release, PI join and owner from the ordinary demand events.
"""
from statistics import mean

import q8_sd_log as sd
import q8_window_log as window

NAMES = ("cold0", "discard1", "hit2", "hit3", "discard4", "cold5")
SCRATCH, LAND = 0x02d20000, 0x03700000
OFFSETS = (4896, 7344, 5152, 7600, 10048, 12240, 12496, 17136)
CODE, RAM_MIN = 0x802501a0, 0xa0257790
PLAN = ("SDOV,HANDOFF_PLAN,arms=" + "/".join(NAMES) +
        ",fold=4,step=21,token=31920,code=8,mask=15,early_jobs=0/8/8/8/8/0,pi=43,second=1610483,router=2252109")
TERMINAL = "SDOV,END,mode=image_c,cases=6,errors=0"
RANK_NAMES = ("discard0","stack1","split2","late3","hit4","hit5","late6","split7","stack8","discard9")
RANK_PLANS = (PLAN.replace("/".join(NAMES), "/".join(RANK_NAMES))
                  .replace("0/8/8/8/8/0", "8/8/8/8/8/8/8/8/8/8"),
              "SDOV,RANK_PLAN,used=0/5/3/10/15/15/10/3/5/0")
RANK_END = "SDOV,END,mode=image_c,cases=10,errors=0"
WATCH_NAMES = RANK_NAMES + tuple(n[:-1]+str(10+i) for i,n in enumerate(RANK_NAMES))
WATCH_PATTERN = "0101010101/1010101010"
WATCH_PLANS = (PLAN.replace("/".join(NAMES), "/".join(WATCH_NAMES))
                   .replace("0/8/8/8/8/0", "/".join(["8"]*20)),
               "SDOV,RANK_PLAN,used=" + "/".join(["0/5/3/10/15/15/10/3/5/0"]*2),
               "SDOV,CHAIN_WATCH_PLAN,band=0,control=0x0b,record="+WATCH_PATTERN)
WATCH_END = "SDOV,END,mode=image_c,cases=20,errors=0"
WATCH_CODE, WATCH_RAM_MIN = 0x802541a0, 0xa025b790
DEPTH_NAMES = ("d22_0","d32_1","d42_2","d43_3","d33_4","d23_5",
               "d23_6","d33_7","d43_8","d42_9","d32_10","d22_11")
DEPTH_OFFSETS = (4896,7344,5152,5408,7600,7856,5664,10048)
DEPTH_SLOTS = ((0,2,3,6), (1,4,5))
DEPTH_PLANS = ("SDOV,HANDOFF_PLAN,arms="+"/".join(DEPTH_NAMES)+
               ",fold=4,step=21,token=31920,code=19,mask=127,early_jobs="+"/".join(["8"]*12)+
               ",pi=43,second=1610483,router=2252109",
               "SDOV,RANK_PLAN,used=23/31/95/127/63/55/55/63/127/95/31/23")
DEPTH_END = "SDOV,END,mode=image_c,cases=12,errors=0"
LONG_NAMES = ("c33_0","l33_1","c43_2","l43_3","c23_4","l23_5",
              "l23_6","c23_7","l43_8","c43_9","l33_10","c33_11")
LONG_PLANS = (DEPTH_PLANS[0].replace("/".join(DEPTH_NAMES), "/".join(LONG_NAMES)),
              "SDOV,RANK_PLAN,used=63/63/127/127/55/55/55/55/127/127/63/63")
CHOICE_NAMES = ("b33_0","r33_1","t33_2","b43_3","r43_4","t43_5",
                "t43_6","r43_7","b43_8","t33_9","r33_10","b33_11")
CHOICE_PLANS = (DEPTH_PLANS[0].replace("/".join(DEPTH_NAMES), "/".join(CHOICE_NAMES)),
                "SDOV,RANK_PLAN,used=63/63/63/127/127/127/127/127/127/63/63/63")
RANGE_NAMES = ("g43_0","r43_1","g32_2","r32_3","g33_4","r33_5",
               "r33_6","g33_7","r32_8","g32_9","r43_10","g43_11")
RANGE_PLANS = (DEPTH_PLANS[0].replace("/".join(DEPTH_NAMES), "/".join(RANGE_NAMES)),
               "SDOV,RANK_PLAN,used=127/127/31/31/63/63/63/63/31/31/127/127",
               "SDOV,RANGE_PLAN,g=min(8;10-d),r=6-d,tail=10-d,prefix_ack=1424,tail_ack=2448")
TABLE_NAMES = ("a3222_0","b3222_1","a3320_2","b3320_3","a2222_4","b2222_5",
               "b2222_6","a2222_7","b3320_8","a3320_9","b3222_10","a3222_11")
PERMANENT = 0x02e60000
TABLE_CLEAR, TABLE_RAM_MIN = 0x8003d600, 0xa02577a0
# The file is ABAB. B0 and D0 have identical contents but different owners.
# The ninth slot is a permanent pin, never an extra early-list descriptor.
TABLE_LAYOUTS = {
    "3222": (437, 2, 108, 10, ("A0","A1","B1","D0","D1","C0","C1","A2"), "B0"),
    "3320": (460, 0, 1, 0, ("A0","C0","B0","A1","A2","C1","B1","B2"), "none"),
    "2222": (312, 1, 60, 1, ("A0","A1","B0","B1","C0","C1","D0","D1"), "none"),
}
TABLE_PLANS = ("SDOV,HANDOFF_PLAN,arms="+"/".join(TABLE_NAMES)+
               ",layouts=3222/3320/2222,mask=255,early_jobs="+"/".join(["8"]*12)+
               ",pi=43,second=1610483,router=2252109",
               "SDOV,RANK_PLAN,used="+"/".join(["255"]*12), RANGE_PLANS[2],
               "SDOV,TABLE_PLAN,a=old,b=new,release=r,permanent_slot=8,permanent_cart=0x02e60000") + tuple(
    f"SDOV,TABLE_LAYOUT,depths={layout},code={code},fold={fold},step={step},layer={layer},"
    f"owners={'/'.join(owners)},permanent={pin}"
    for layout, (code, fold, step, layer, owners, pin) in TABLE_LAYOUTS.items())
DEEP = frozenset(DEPTH_NAMES + LONG_NAMES + CHOICE_NAMES + RANGE_NAMES)


def carry_mask(name):
    """Derive policy independently of both the reported mask and PI order."""
    if name in TABLE_NAMES:
        return 8 if name[0] == "a" else 14
    if name in CHOICE_NAMES:
        return {"b": 0, "r": 8, "t": 14}[name[0]]
    if name in RANGE_NAMES:
        return 12 if name[1:3] == "32" else 14
    return 15 if name in LONG_NAMES and name.startswith("l") else 0


def depth(name):
    return 0 if name.startswith("cold") else 8


def hot(name):
    """Verified logical prefix length per rank."""
    if name in TABLE_NAMES:
        return tuple(map(int, name[1:5]))
    if name in DEEP:
        return int(name[1]), int(name[2]), 0, 0
    a, b = {"cold":(0,0), "discard":(0,0), "hit":(2,2),
            "stack":(2,0), "split":(1,1), "late":(0,2)}[name.rstrip("0123456789")]
    return a, b, 0, 0


def demand(name):
    return 40 - sum(hot(name))


def source_address(name, rank, offset):
    page, inner = divmod(offset, sd.PAGE)
    if name in TABLE_NAMES:
        *_, owners, pin = TABLE_LAYOUTS[name[1:5]]
        owner = "ABCD"[rank]+str(page)
        if owner == pin:
            return PERMANENT+inner
        slot = owners.index(owner)
    elif name in DEEP:
        slot = DEPTH_SLOTS[rank][page]
    else:
        slot = 2*page+rank
    return LAND+slot*sd.PAGE+inner


def table_pages(rows, a_lba):
    base = a_lba-4896
    if not 0 < base <= 2**32-9792:
        raise ValueError("invalid table file extent")
    pages = {}
    for layout, (_, _, _, _, owners, _) in TABLE_LAYOUTS.items():
        pages[layout] = []
        for slot, owner in enumerate(owners):
            off = (4896 if owner[0] in "AC" else 7344)+256*int(owner[1])
            cart = LAND+slot*sd.PAGE
            if next(rows, "") != (f"SDOV,HANDOFF_PAGE,layout={layout},slot={slot},owner={owner},"
                                  f"file_sector={off},lba={base+off},cart={cart:#010x},sectors=256"):
                raise ValueError("incorrect table slot owner, file sector or landing address")
            pages[layout].append(dict(slot=slot, owner=owner, file_sector=off,
                                      lba=base+off, cart=cart, sectors=256))
    return pages


def pages(rows, a_lba, offsets=OFFSETS):
    """The eight destinations end exactly at the start of the USB reserve."""
    base = a_lba - offsets[0]
    if not 0 < base <= 2**32-max(offsets)-256:
        raise ValueError("out of range handoff extents")
    result = []
    for i, off in enumerate(offsets):
        r = sd.record(next(rows, ""), "HANDOFF_PAGE", "slot file_sector lba cart sectors")
        if r != dict(slot=i, file_sector=off, lba=base+off, cart=LAND+i*sd.PAGE, sectors=256):
            raise ValueError("wrong handoff source, length or landing address")
        result.append(r)
    return result


def _landing(rows, name, phase):
    expected = "file" if phase == "post" and depth(name) else "poison"
    for i in range(8):
        target = LAND+i*sd.PAGE
        if next(rows, "") != (f"SDOV,HANDOFF_LANDING,case={name},phase={phase},slot={i},cart={target:#010x},"
                              f"bytes={sd.PAGE},expect={expected},bad=0,guard=0,ok=1"):
            raise ValueError("incorrect poison, landing contents or guard")
    if phase == "post" and next(rows, "") != (f"SDOV,HANDOFF_GUARD,case={name},cart={LAND-512:#010x},"
                                             "bytes=512,bad=0,ok=1"):
        raise ValueError("changed lower landing guard")
    if name in TABLE_NAMES and next(rows, "") != (
            f"SDOV,HANDOFF_PERMANENT,case={name},phase={phase},owner=B0,cart={PERMANENT:#010x},"
            f"bytes={sd.PAGE},bad=0,guard_lo=0,guard_hi=0,ok=1"):
        raise ValueError("incorrect permanent B0 data, address or guard")


def _read(rows, name, tag, fields):
    r = sd.record(next(rows, ""), "HANDOFF_"+tag, "case "+fields)
    if r.pop("case") != name:
        raise ValueError("interleaved early and demand experiments")
    return r


def _polls(rows, name, t, base):
    summary = _read(rows, name, "POLLS", "total retained head")
    n = depth(name)
    k = summary["retained"]
    if (summary["head"] != n or not (1 <= k <= min(n+2, summary["total"]) if n else
                                     k == summary["total"] == t["router_head"] == 0)):
        raise ValueError("incorrect early list summary")
    previous, last, head = t["router_lo"], -1, 0
    kept = []
    for i in range(k):
        r = _read(rows, name, "POLL", "index lo hi status head")
        index, raw, progress = r["index"], r["status"], r["head"]
        lo, hi = ((r[tag]-base) & sd.MASK for tag in ("lo", "hi"))
        drained = progress == n and not raw & 0x8000
        if ((not i and (index or progress != t["router_head"])) or not last < index < summary["total"]
                or not previous <= lo < hi <= t["join_hi"] or (i and lo-previous < 2343*(index-last))
                or raw >> 28 != 8 or raw & 63 != n or raw >> 16 & 63 != progress
                or not head <= progress <= n or (i and head == progress and not drained)
                or drained != (i == k-1) or (drained and index+1 != summary["total"])):
            raise ValueError("invalid early HEAD observation or handoff before idle")
        kept.append(dict(r, lo=lo, hi=hi))
        previous, last, head = hi, index, progress
    return dict(summary, visits=kept)


def _trains(rows, name, t, base):
    transfers = []
    last = t["post_hi"]
    for i, (band, cart, _, size) in enumerate(window.fragments()):
        r = _read(rows, name, "PI", "id band cart dram bytes launch_lo len_lo launch_hi join_lo status join_hi")
        expected = 0x64800 + band*0xd000 + cart-(0x10087000+band*52224)
        if ((r["id"], r["band"], r["cart"], r["dram"], r["bytes"]) !=
                (str(i), band, cart, expected, size) or r["status"] & 4):
            raise ValueError("incorrect attention PI source, page cut, destination or status")
        for field in window.PI_KEYS:
            r[field] = (r[field]-base) & sd.MASK
        lo, length, hi, wait, end = (r[field] for field in window.PI_KEYS)
        if not last <= lo <= length < hi <= wait < end <= t["router_lo"]:
            raise ValueError("unordered early PI launches or late join")
        transfers.append(r)
        last = end
    if (transfers[28]["join_hi"] != t["first_done"] or transfers[-1]["join_hi"] != t["second_done"]
            or transfers[29]["launch_lo"] < t["second_lo"]
            or _read(rows, name, "PI_CHECK", "bytes bad guard ok") !=
            dict(bytes=32*52224, bad=0, guard=0, ok=1)):
        raise ValueError("incorrect PI train endpoint, CRC or guard")
    return transfers


def read(rows, name):
    _landing(rows, name, "pre")
    t = _read(rows, name, "TIMING", "early_lo stage_lo stage_hi post_lo post_hi first_done second_lo "
              "second_done router_lo router_head join_hi switch_lo switch_hi demand_lo demand_hi end_head ok")
    base = t["early_lo"]
    # Empty-list control does not record stage stamps. Preserve genuine
    # zeros on other arms where the Count register may have wrapped.
    empty_stage = (t["stage_lo"], t["stage_hi"]) == (0, 0)
    for key in t:
        if key not in ("router_head", "end_head", "ok"):
            t[key] = (t[key]-base) & sd.MASK
    if depth(name):
        staged = 0 < t["stage_lo"] < t["stage_hi"] <= t["post_lo"] < t["post_hi"]
    else:
        staged = empty_stage and t["post_lo"] == t["post_hi"]
        t["stage_lo"] = t["stage_hi"] = None
    if (not staged or t["ok"] != 1 or t["end_head"] != depth(name)+demand(name)
            or not t["post_hi"] < t["first_done"] <= t["second_lo"] < t["second_done"] <= t["router_lo"]
            <= t["join_hi"] <= t["switch_lo"] < t["switch_hi"] <= t["demand_lo"] < t["demand_hi"] < 2**31
            or t["second_lo"]-t["post_hi"] < window.SECOND or t["router_lo"]-t["post_hi"] < window.OBSERVE):
        raise ValueError("incorrect early-list timing, switch or terminal HEAD")
    choice = {}
    if name in CHOICE_NAMES or name in RANGE_NAMES or name in TABLE_NAMES:
        c = sd.record(next(rows, ""), "CHOICE", "case code ranks lo hi mask")
        a, b, c_depth, d = hot(name)
        slots = range(8) if name in TABLE_NAMES else DEPTH_SLOTS[0][:a] + DEPTH_SLOTS[1][:b]
        for k in ("lo", "hi"):
            c[k] = (c[k]-base) & sd.MASK
        if (c["case"] != name or c["code"] != 125*a + 25*b + 5*c_depth + d
                or c["ranks"] != carry_mask(name) or c["mask"] != sum(1 << s for s in slots)
                or not t["switch_lo"] <= c["lo"] < c["hi"] <= t["switch_hi"]):
            raise ValueError("incorrect rank choice, lookup window or landing mask")
        choice["choice"] = c
    polls = _polls(rows, name, t, base)
    pubs, routes = [], []
    for _ in range(7):
        r = _read(rows, name, "DEMAND", "first jobs stage_lo encode_hi stage_hi post_lo post_hi")
        for field in ("stage_lo", "encode_hi", "stage_hi", "post_lo", "post_hi"):
            r[field] = (r[field]-base) & sd.MASK
        if not (t["demand_lo"] <= r["stage_lo"] < r["encode_hi"] < r["stage_hi"]
                <= r["post_lo"] < r["post_hi"] <= t["demand_hi"]):
            raise ValueError("invalid demand descriptor stage or TAIL interval")
        pubs.append(r)
        # ROUTE rows follow PUB in the guest's event order.
        while (rows.current or "").startswith("SDOV,HANDOFF_ROUTE,"):
            piece = _read(rows, name, "ROUTE", "band part slot logical cart bytes ready_head")
            routes.append(dict(piece, publication=len(pubs)))
    early = _trains(rows, name, t, base)
    _landing(rows, name, "post")
    return dict(origin_count=base, timing=t, polls=polls, publications=pubs, routes=routes,
                transfers=early, **choice)


def finish(case, early):
    """Cross-check the early report against independently decoded timed rows."""
    t = early["timing"]
    d = t["demand_lo"]
    if ((case["origin_count"]-early["origin_count"]) & sd.MASK != d
            or t["demand_hi"]-d != case["total_count"] or len(case["publications"]) != 7
            or (early["origin_count"]-case["kernel"]["hi"]) & sd.MASK >= 2**31):
        raise ValueError("demand clock or kernel selection disagrees with handoff")
    for stage, pub in zip(early["publications"], case["publications"], strict=True):
        if (stage["first"], stage["jobs"], stage["stage_lo"], stage["post_hi"]) != (
                pub["first"], pub["jobs"], d+pub["start"], d+pub["end"]):
            raise ValueError("demand stages disagree with publication")
    expected = []
    for x in case["transfers"]:
        if LAND <= x["offset"] < LAND+8*sd.PAGE:
            slot, inner = divmod(x["offset"]-LAND, sd.PAGE)
        elif case["case"] in TABLE_NAMES and PERMANENT <= x["offset"] < PERMANENT+sd.PAGE:
            slot, inner = 8, x["offset"]-PERMANENT
        else:
            continue
        page = slot//2
        if case["case"] in TABLE_NAMES:
            *_, owners, pin = TABLE_LAYOUTS[case["case"][1:5]]
            owner = (owners+(pin,))[slot]
            if owner[0] != "ABCD"[x["index"]//28]:
                raise ValueError("physical source belongs to another rank")
            page = int(owner[1])
        elif case["case"] in DEEP:
            rank = x["index"]//28
            if rank >= 2 or slot not in DEPTH_SLOTS[rank][:hot(case["case"])[rank]]:
                raise ValueError("read outside selected deep prefix")
            page = DEPTH_SLOTS[rank].index(slot)
        expected.append(dict(band=x["index"], part=x["part"], slot=slot, logical=page*sd.PAGE+inner,
                             cart=x["offset"], bytes=x["bytes"], ready_head=8,
                             publication=sum(p["end"] <= x["start"] for p in case["publications"])))
    if expected != early["routes"] or sum(x["bytes"] for x in expected) != sum(hot(case["case"]))*sd.PAGE:
        raise ValueError("handoff route disagrees with landed bytes or publication order")
    case.update(handoff=early, combined_count=t["demand_hi"], early_count=d,
                early_post=t["post_hi"], drain_count=t["join_hi"]-t["router_lo"],
                switch_count=d-t["join_hi"], routed_bytes=sum(x["bytes"] for x in expected))


def summarize(result, plan):
    result["landing"] = plan
    for name, summary in result["summary"].items():
        group = [case for case in result["cases"] if case["arm"] == name]
        for k in ("combined_count", "early_count", "early_post", "drain_count", "switch_count", "routed_bytes"):
            summary[k] = mean(x[k] for x in group)
    return result

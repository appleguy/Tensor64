"""Check paired, ordinary-SDRAM PI page-crossing probes.

Only the single-LEN seam arm is under test. A repeatable byte mismatch
there is a negative result, provided both controls, all guards, transport
and restoration still pass. It must never qualify a timing or a speedup.
"""
from collections import deque

import q8_pipe_log as pipe
from sc64_trace import MASK, fields, uint

PLAN = "CROSS,PLAN,passes=4,geometries=9,cases=108,dram=0x00600000,guard=2048,page=131072"
END = "CROSS,END,mode=image_c,cases=108,skips=0,errors=0"
FALLBACK = "CROSS,END,mode=fallback,cases=72,skips=36,errors=0"
TERMINALS = tuple(END[:-1]+str(n) for n in range(37)) + (FALLBACK,)
SHAPES = ((27648,20480), (27648,13312), (27648,6144), (18432,8192),
          (18432,10240), (26880,1280), (26880,24832), (27648,4096), (52224,4096))
ORDERS = ("plain cross split", "split plain cross", "cross plain split", "split cross plain")
DRAM = 0x600000
PI_KEYS = ("id part cart dram bytes launch_lo len_lo launch_hi poll_lo status seen_busy "
           "first_busy_lo last_busy_lo status_hi final idle join_hi")


def read(rows, tag, keys, *, prefix="CROSS"):
    if not rows:
        raise ValueError(f"missing {prefix} {tag}")
    row = rows.popleft().split(",")
    data = fields(row[2:])
    if row[:2] != [prefix, tag] or set(data) != set(keys.split()):
        raise ValueError(f"invalid {prefix} {tag} row")
    return {k:v if k in ("arm","mode","reason") else uint(v,32) for k,v in data.items()}


def plans():
    i = 0
    for run, order in enumerate(ORDERS):
        seam = 0x10100000 if run in (0,3) else 0x10200000
        for k in (range(9) if run < 2 else reversed(range(9))):
            size, left = SHAPES[k]
            for arm in order.split():
                cart = seam-left-(65536 if arm == "plain" else 0)
                yield {"id":i, "pass":run, "shape":k, "arm":arm, "cart":cart,
                       "dram":DRAM, "bytes":size, "left":left, "seam":seam,
                       "fragments":2 if arm == "split" else 1}
                i += 1


def transfers(rows, plan):
    parts = []
    widths = [plan["bytes"]]
    if plan["arm"] == "split":
        widths = [plan["left"], plan["bytes"]-plan["left"]]
    for j, size in enumerate(widths):
        p = read(rows, "PI", PI_KEYS)
        off = plan["left"] if j else 0
        if ((p["id"],p["part"],p["cart"],p["dram"],p["bytes"]) !=
                (plan["id"],j,plan["cart"]+off,DRAM+off,size)):
            raise ValueError("wrong part, source, destination or length")
        if j == 0:
            origin = p["launch_lo"]
        busy = bool(p["status"] & 3)
        if (p["idle"] != 1 or p["final"] & 7 or p["status"] & 4
                or p["seen_busy"] != busy or (busy and p["first_busy_lo"] != p["poll_lo"])
                or (not busy and (p["first_busy_lo"] or p["last_busy_lo"]))):
            raise ValueError("inconsistent PI busy, error or final status")
        stamps = ["launch_lo","len_lo","launch_hi","poll_lo"]
        if busy:
            stamps.extend(("first_busy_lo","last_busy_lo"))
        else:
            p["first_busy_lo"] = p["last_busy_lo"] = None
        stamps.extend(("status_hi","join_hi"))
        ticks = [(p[k]-origin)&MASK for k in stamps]
        p.update(zip(stamps,ticks))
        if (ticks != sorted(ticks) or ticks[-1] >= 1<<31
                or p["status_hi"] <= p["len_lo"] or (j and ticks[0] < parts[-1]["join_hi"])):
            raise ValueError("impossible PI or inter-fragment timeline")
        # A busy DMA sample bounds completion from below. IO_BUSY alone
        # cannot certify a DMA is still in progress. Account for Count ticks.
        lo = p["last_busy_lo"] if p["status"] & 1 else p["len_lo"]
        p["start"] = [p["len_lo"],p["launch_hi"]+1]
        p["finish"] = [lo,p["status_hi"]+1]
        p["service"] = [max(0,lo-p["start"][1]),p["finish"][1]-p["len_lo"]]
        parts.append(p)
    return origin, parts


def image_profile(rows, prefix):
    """Check Image C before the PI profile is armed, or recognize the emulator."""
    image = read(rows, "IMAGE", "mode boot tuned fast_raw trace_raw ok", prefix=prefix)
    fast, trace = image["fast_raw"]>>16, image["trace_raw"]>>16
    supported = fast == 0x5b00 and trace == 0x0800
    mode = "image_c" if supported else "fallback"
    if ((image["mode"],image["tuned"],image["ok"]) != (mode,0x000f0028,1)
            or (fast>>8 == 0x5b and (fast != 0x5b00 or trace & 0x8000))
            or (supported and image["boot"] != 0x03071240)):
        raise ValueError(f"inconsistent {prefix} initial signature or PI profile")
    return image, mode, supported


def image_and_display(rows, prefix):
    """Shared 320-wide profile for the two ordinary SDRAM PI fixtures."""
    image, mode, supported = image_profile(rows, prefix)
    vi = read(rows,"VI","control origin width v_start v_sync",prefix=prefix)
    if vi["control"] & 3 != 2 or vi["width"] != 320 or not 0 < vi["origin"] <= DRAM-2048-320*512*4:
        raise ValueError("unexpected display placement")
    return image, vi, mode, supported


def verify(lines):
    rows = deque(lines)
    if not rows or rows.popleft() != PLAN:
        raise ValueError("wrong CROSS plan")
    image, vi, mode, supported = image_and_display(rows, "CROSS")
    cases, skipped, failed = [], [], []
    for expected in plans():
        arm = read(rows,"CASE","id pass shape arm cart dram bytes left seam fragments")
        i = arm["id"]
        if arm != expected:
            raise ValueError(f"wrong geometry or order at CROSS {i}")
        if not supported and arm["arm"] == "cross":
            if read(rows,"SKIP","id reason") != dict(id=i,reason="boot_timing"):
                raise ValueError("expected boot-timing skip")
            skipped.append(i)
            continue
        origin, parts = transfers(rows,arm)
        check = read(rows,"CHECK","id words bad before after ok")
        if (check["id"] != i or check["words"] != arm["bytes"]//4
                or check["bad"] > check["words"] or check["before"] or check["after"]
                or check["ok"] != int(not check["bad"])
                or (check["bad"] and arm["arm"] != "cross")):
            raise ValueError(f"invalid guards, control data or check at CROSS {i}")
        if check["bad"]:
            failed.append(i)
        p = read(rows,"PROFILE","id boot data restored fast_on fast_end fast_off ok")
        profile = pipe.check_profile({**p,"pass":p["id"],"mode":mode},image,i)
        cases.append(dict(arm=arm,origin_count=origin,parts=parts,check=check,profile=profile))
    terminal = TERMINALS[len(failed)] if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("wrong CROSS terminal, error count or extra rows")
    valid = supported and not failed
    return dict(mode=mode,image=image,view=vi,cases=cases,skipped=skipped,
                failed_crossings=failed,terminal=terminal,timing_usable=valid,
                crossing_verified=valid,units="Count relative to first launch_lo in each case")

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22

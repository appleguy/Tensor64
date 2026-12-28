"""Independent Image C service receipt. The host observes completion in intervals.

PI status is sampled without intervening work. Type-5 levels record DAT and
DMA, not the final SDRAM write. Never use a delayed HEAD to time a card job.
"""
from collections import deque

import q8_mixed_log as mixed
import q8_pipe_log as pipe
import q8_sd_engine as engine
import q8_sd_stream as stream
from sc64_trace import MASK, fields, uint

END = "JOINT,END,cases=10,errors=0"
PLAN = ("JOINT,PLAN,cases=10,jobs=16,page=131072,pi_bytes=4194304,"
        "delay=4000000,poll_us=50,control=0x0b")
ORDER = ("s_0", "p64_1", "j64_2", "p16_3", "j16_4",
         "j16_5", "p16_6", "j64_7", "p64_8", "s_9")
KIND = {"s": (16, 0), "p64": (0, 65536), "p16": (0, 16384),
        "j64": (16, 65536), "j16": (16, 16384)}
PI_BASE, TOTAL = 0x10080000, 4 << 20
CLOCK = "launch_lo len_lo launch_hi poll_lo busy_lo idle_hi join_hi".split()


def read(rows, tag, keys, name=None):
    row = engine._pop(rows).split(",")
    data = fields(row[2:])
    if (row[:2] != ["JOINT", tag] or data.pop("case", None) != name
            or set(data) != set(keys.split())):
        raise ValueError(f"{name}: invalid JOINT {tag}")
    return {k: v if k=="mode" else uint(v, 32) for k,v in data.items()}


def quiet(cap, origin, case):
    # Control: same recorder and marker pair, TAIL stays at zero.
    info = engine._levels(cap)
    if any(v for _,v in info["states_ns"]):
        raise ValueError(f"{case['case']}: SD activity during PI-only control")
    return info


def fragments(raw, item, chunk, dram):
    """Normalize wrapped timestamps, retaining both edges and inter-request gaps."""
    origin = item["origin_count"]
    prev = None
    for i, p in enumerate(raw):
        stamps = tuple((p[k]-origin) & MASK for k in CLOCK)
        t = dict(zip(CLOCK,stamps))
        if (p["id"] != i or stamps != tuple(sorted(stamps))
                or stamps[0] < (prev["join_hi"] if prev else item["post_count"])
                or t["join_hi"] > item["first_poll"]
                or p["status"] & 4 or p["final"] & 7
                or (not p["status"] & 3 and t["busy_lo"] != t["poll_lo"])):
            raise ValueError(f"{item['case']}: bad PI sequence or status at {i}")
        start = [t["len_lo"],t["launch_hi"]+1]
        finish = [t["busy_lo"] if p["status"] & 1 else start[0],t["idle_hi"]+1]
        # Count has a one-tick quantization width even for ordered timestamps.
        service = [max(0,finish[0]-start[1]),finish[1]-start[0]]
        if service[1]<=0:
            raise ValueError("empty PI timing interval")
        gap = None if not prev else [max(0,start[0]-prev["finish"][1]),
                                      start[1]-prev["finish"][0]]
        prev = dict(t,id=i,bytes=chunk,dram=dram+i*chunk,cart=PI_BASE+i*chunk,
                    status=p["status"],final=p["final"],start=start,finish=finish,
                    service=service,gap=gap)
        yield prev


def verify(lines):
    rows = deque(lines)
    image = read(rows,"IMAGE","mode boot tuned fast_raw trace_raw ok")
    if ((image["mode"],image["boot"],image["tuned"],image["fast_raw"]>>16,
         image["trace_raw"]>>16,image["ok"]) !=
            ("image_c",0x03071240,0x000f0028,0x5b00,0x0800,1)
            or engine._pop(rows)!=PLAN):
        raise ValueError("wrong joint image, profile or plan")
    windows = []
    for i,(offset,cart) in enumerate(((4896,0x02000000),(7344,0x02140000))):
        w = read(rows,"EXTENT","id file_sector lba cart sectors")
        if ((w["id"],w["file_sector"],w["cart"],w["sectors"])!=(i,offset,cart,2048)
                or not offset < w["lba"] <= (1<<32)-2048
                or (i and w["lba"]-offset!=windows[0]["lba"]-4896)):
            raise ValueError("incorrect A/F extent")
        windows.append(w)
    cases = []
    for number,name in enumerate(ORDER):
        arm = name.split("_")[0]
        jobs,chunk = KIND[arm]
        count = TOTAL//chunk if chunk else 0
        a = read(rows,"ARM","pass jobs chunk fragments cart dram",name)
        dram = a["dram"]
        if ((a["pass"],a["jobs"],a["chunk"],a["fragments"],a["cart"])
                != (number,jobs,chunk,count,PI_BASE) or dram%2048
                or not 2048 <= dram <= (8<<20)-TOTAL-2048
                or (cases and cases[0]["dram"]!=dram)):
            raise ValueError(f"{name}: unmatched arm or buffer")
        fill = read(rows,"PREFILL","lba bad guard ok",name)
        if (fill["bad"] or fill["guard"] or fill["ok"]!=1
                or not 1<=fill["lba"]-windows[0]["lba"]<=2048-128
                or (cases and cases[0]["prefill"]["lba"]!=fill["lba"])):
            raise ValueError(f"{name}: prefill or guard failed")
        stage = read(rows,"STAGE","lo hi",name)
        raw = [read(rows,"PI","id launch_lo len_lo launch_hi poll_lo status busy_lo idle_hi final join_hi",
                    name) for _ in range(count)]
        check = read(rows,"CHECK","pi_bytes pi_bad pi_guard sd_bytes sd_bad sd_guard ok",name)
        if check != dict(pi_bytes=chunk*count,sd_bytes=2<<20,pi_bad=0,pi_guard=0,
                         sd_bad=0,sd_guard=0,ok=1):
            raise ValueError(f"{name}: payload or guard mismatch")
        item = mixed._activity(rows,name,number,jobs,
                               profile=stream._watch_profile if jobs else quiet)
        origin = item["origin_count"]
        lo,hi = ((origin-stage[k])&MASK for k in ("lo","hi"))
        if not 0<=hi<lo<1<<31 or (not chunk and item["first_poll"]<item["post_count"]+4000000):
            raise ValueError(f"{name}: invalid staging or quiet delay")
        pi = list(fragments(raw,item,chunk,dram))
        p = read(rows,"PROFILE","pass boot data restored fast_on fast_end fast_off ok")
        profile = pipe.check_profile(dict(p,mode="image_c"),image,number)
        item.update(arm=arm,jobs=jobs,chunk=chunk,dram=dram,stage=[-lo,-hi],
                    profile=profile,pi=pi,prefill=fill,check=check)
        cases.append(item)
    if list(rows)!=[END]:
        raise ValueError("unexpected joint records or missing terminal")
    return dict(mode="image_c",image=image,windows=windows,cases=cases,
                trace_usable=all(not c["trace"]["problems"] for c in cases),
                timing_usable=True,units="CP0 Count relative to post_lo except raw trace")

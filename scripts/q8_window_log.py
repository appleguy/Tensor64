"""Validate simultaneous SD pages and the two PI trains of the v6 layer-0 fixture."""
from collections import deque

import q8_mixed_log as mix
from q8_mixed_log import MASK, engine, pipe
from sc64_trace import fields, uint

NAMES = ("c7_0", "r7_1", "j7_2", "j8_3", "r8_4", "c8_5",
         "c8_6", "r8_7", "j8_8", "j7_9", "r7_10", "c7_11")
PLAN = ("MIX,WINDOW_PLAN,arms=" + "/".join(NAMES) +
        ",jobs=7/8,bands=32,fragments=43,band_bytes=52224,poll_us=50,control=0x0b,"
        "second=1610483,observe=2252109")
ORDER = dict(c="A0 A1 A2 A3 A4 A5 A6 A7", r="A0 B0 C0 D1 A1 B1 C1 D0",
             j="A0 F0 A1 F1 A2 F2 A3 F3")
PAGE, END, SECOND, OBSERVE = 131072, 0x03800000, 1610483, 2252109
PI_KEYS = ("launch_lo", "len_lo", "launch_hi", "join_lo", "join_hi")
VI_NAMES = tuple("low196_0/high196_1/high430_2/low430_3/low430_4/high430_5/high196_6/low196_7".split("/"))
VI_PLAN = "MIX,WINDOW_PLAN,arms=" + "/".join(VI_NAMES) + ",jobs=8,bands=" + PLAN.split(",bands=")[1]


def _vi_row(rows, tag, name, key, expected, ints):
    parts = engine._pop(rows).split(",")
    data = fields(parts[2:])
    if (parts[:2] != ["MIX", tag] or data.pop("case", None) != name or
            data.pop(key, None) != expected or set(data) != set(ints.split())):
        raise ValueError(f"invalid {tag} for {name}")
    return {k: uint(v, 32) for k, v in data.items()}


def _config(rows, name, when):
    state = _vi_row(rows, "VI_CONFIG", name, "when", when,
                    "lo current hi origin control width v_start v_sync x_scale y_scale h_start")
    if not 0 < ((state["hi"]-state["lo"]) & MASK) < 2**31:
        raise ValueError(f"bad VI span in {name}")
    return state


def _vi_target(band, high, origin_test=False):
    if origin_test:
        if band < 8:
            return (0x200000 if high ^ (band >= 4) else 0x100000) + (band % 4)*0xe000
        if band < 17:
            return 0x080000 + (band-8)*0xe000
        return 0x138000 + (band-17)*0xd000
    if band < 8:
        upper = high ^ (band >= 4)
        start, local = (0x180000 if upper else 0x80000), band % 4
    elif band < 22:
        start, local = 0xb8000, band-8
    else:
        start, local = 0x1b8000, band-22
    return start + 0xe000*local


def _expert(rows, tag, letter, name=None):
    prefix, kind, *args = engine._pop(rows).split(",")
    data = fields(args)
    if ((prefix, kind) != ("MIX", tag) or data.pop("case", None) != name or
            data.pop("expert", None) != letter):
        raise ValueError(f"expected {tag} for {letter} in {name}")
    return {k:uint(v, 32) for k,v in data.items()}


def _source(rows):
    first = None
    for i, (letter, pages) in enumerate(zip("ABCDEF", (8, 2, 2, 2, 0, 4))):
        row = _expert(rows, "EXTENT", letter)
        offset = (i+2)*2448
        if first is None:
            first = row.get("lba", 0)-offset
        if not 0 < first <= 2**32 - 17136 - 1024 or row != dict(
                file_sector=offset, lba=first+offset, sectors=pages*256):
            raise ValueError("SD extent does not match the approved window")
    return first


def _pages(rows, name, base, count, vi=None):
    start = END - PAGE*count
    if mix._read(rows, "WINDOW_ARM", "jobs cart", name) != dict(jobs=count, cart=start):
        raise ValueError("wrong cart region")
    if vi is not None:
        arm = _vi_row(rows, "VI_ARM", name, "dram", vi["dram"], "target")
        if arm["target"] != vi["target"]:
            raise ValueError("unexpected VI target")
    pages = []
    for i, (letter, page) in enumerate(ORDER["r" if vi is not None else name[0]].split()[:count]):
        row = _expert(rows, "JOB", letter, name)
        offset = (ord(letter)-ord("A")+2)*2448 + int(page)*256
        if row != dict(index=i, page=int(page), file_sector=offset, lba=base+offset,
                       cart=start+i*PAGE, bytes=PAGE):
            raise ValueError("incorrect page order, length or destination")
        pages.append(dict(row, expert=letter))
    pre = mix._read(rows, "PREFILL", "index source_lba bytes bad guard ok", name)
    if vi is not None:
        for when in ("arm","done"):
            vi[when] = _config(rows, name, when)
        gate = mix._read(rows, "VI_GATE", "target lo current hi ok", name)
        if (gate["ok"] != 1 or gate["target"] != vi["target"] or
                gate["current"] & 0x3fe != vi["target"]):
            raise ValueError("phase gate missed")
        vi["gate"] = gate
    poison = pre.pop("source_lba")
    expected = dict(index=0, bytes=PAGE*count, bad=0, guard=0, ok=1)
    if (not 1 <= poison-base-4896 <= 2048-128 or pre != expected
            or mix._read(rows, "CHECK", "index bytes bad guard ok", name) != expected):
        raise ValueError("invalid SD prefill, readback or guard")
    return pages, poison


def fragments(vi=None):
    for band in range(32):
        offset = 0
        while offset < 52224:
            cart = 0x10087000 + 52224*band + offset
            size = min(52224-offset, PAGE-cart%PAGE)
            dram = (0x3b000+0xd000*band if vi is None else
                    _vi_target(band, vi["dram"] == "high", vi.get("origin_test", False)))
            yield band, cart, dram+offset, size
            offset += size


def _trains(rows, name, vi=None):
    r = mix._read(rows, "SCHEDULE", "stage_lo stage_hi first_done second_lo second_done "
                  "observe_lo second_late observe_late fragments", name)
    pi = []
    for i, expected in enumerate(fragments(vi)):
        f = mix._read(rows, "PI", "id band cart dram bytes launch_lo len_lo launch_hi join_lo status join_hi", name)
        if ((f["band"], f["cart"], f["dram"], f["bytes"]) != expected
                or f["id"] != i or f["status"] & 4):
            raise ValueError(f"{name}: noncanonical PI fragment {i}")
        if vi is not None and f["band"] < 4:
            v = mix._read(rows, "PI_VI", "id band start_lo start_current start_hi "
                          "end_lo end_current end_hi", name)
            if (v["id"], v["band"]) != (i, f["band"]):
                raise ValueError("mismatched PI and VI sample")
            f["vi"] = v
        pi.append(f)
    check = mix._read(rows, "PI_CHECK", "bytes bad guard ok", name)
    if r["fragments"] != 43 or check != dict(bytes=32*52224, bad=0, guard=0, ok=1):
        raise ValueError(f"{name}: PI guard, CRC or count failed")
    return r, pi


def _join(item, stamps, pi, vi=None):
    """Normalize times to the end of the list post across a Count wrap."""
    base = item["origin_count"] + item["post_count"]
    first_poll = item["first_poll"] - item["post_count"]
    a, b = ((item["origin_count"] - stamps["stage_"+k]) & MASK for k in ("lo","hi"))
    if not 0 < b < a < 2**31:
        raise ValueError("list staged after publication")
    previous = 0
    for f in pi:
        for key in PI_KEYS:
            f[key] = (f[key] - base) & MASK
        lo, length, hi, join, end = (f[k] for k in PI_KEYS)
        if not previous <= lo <= length < hi <= join < end <= first_poll:
            raise ValueError("PI overlap or join outside calendar")
        previous = end
        if "vi" in f:
            v = f["vi"]
            for stamp in ("start_lo", "start_hi", "end_lo", "end_hi"):
                v[stamp] = (v[stamp] - base) & MASK
            if not (v["start_lo"] < v["start_hi"] <= lo < end <= v["end_lo"] < v["end_hi"] <= first_poll):
                raise ValueError("VI samples do not bracket PI transfer")
            previous = v["end_hi"]
    first, second, done, observe = ((stamps[k]-base) & MASK for k in
                                    ("first_done","second_lo","second_done","observe_lo"))
    if (first != pi[28]["join_hi"] or done != pi[42]["join_hi"]
            or not max(first, SECOND) <= second <= pi[29]["launch_lo"]
            or not max(done, OBSERVE) <= observe <= first_poll
            or pi[29]["launch_lo"]-SECOND != stamps["second_late"]
            or first_poll-OBSERVE != stamps["observe_late"]):
        raise ValueError("incorrect PI phase or HEAD timestamp")
    item.update(pi=pi, stage_count=a-b, first_done=first, second_start=pi[29]["launch_lo"],
                second_done=done, observe_late=first_poll-OBSERVE, second_late=stamps["second_late"],
                first_head=item["polls"][0]["head"], first_sample=first_poll,
                last_sample=item["guest_count"]-item["post_count"])
    if vi is not None:
        gate = vi["gate"]
        before = [(item["origin_count"] - gate[k]) & MASK for k in ("hi","lo")]
        if (not 0 < before[0] < before[1] < 2**31 or
                item["watch"]["vi_in"] != gate["current"] & 1023):
            raise ValueError("VI gate order")
        item["vi"] = vi


def verify(lines, *, video=False, origin_test=False):
    rows = deque(lines)
    image = pipe._read(deque([engine._pop(rows).split(",")]), "IMAGE", "mode boot tuned fast_raw trace_raw ok")
    if ((image["boot"], image["tuned"], image["ok"]) != (0x03071240, 0x000f0028, 1)
            or engine._pop(rows) != (VI_PLAN if video else PLAN)):
        raise ValueError("unexpected boot tuple or window plan")
    boot_vi = _config(rows, "boot", "boot") if video and image["mode"] == "fallback" else None
    fallback = bool(rows and rows[0] == "MIX,UNSUPPORTED,reason=sc64_signature")
    if fallback:
        rows.popleft()
        if image["mode"] != "fallback" or image["fast_raw"] or image["trace_raw"]:
            raise ValueError("fallback image mismatch")
    elif (image["mode"], image["fast_raw"] >> 16, image["trace_raw"] >> 16) != ("image_c", 0x5b00, 0x0800):
        raise ValueError("need idle Image C")
    base = None if fallback else _source(rows)
    cases, poison = [], None
    for i, name in enumerate(() if fallback else (VI_NAMES if video else NAMES)):
        vi = dict(dram="high" if name.startswith("high") else "low",
                  target=196 if "196" in name else 430) if video else None
        if origin_test:
            vi["origin_test"] = True
        n = 8 if video else int(name[1])
        pages, source = _pages(rows, name, base, n, vi)
        if poison is not None and source != poison:
            raise ValueError("inconsistent poison")
        poison = source
        stamps, pi = _trains(rows, name, vi)
        item = mix._activity(rows, name, i, n)
        profile = pipe._profile(deque([engine._pop(rows).split(",")]), image, i)
        if profile["fast_end"] != item["fast"]:
            raise ValueError("inconsistent FAST state")
        _join(item, stamps, pi, vi)
        item.update(pages=pages, profile=profile)
        cases.append(item)
    mode = image["mode"]
    if list(rows) != [f"MIX,END,mode={mode},cases={len(cases)},errors=0", "Q8PIPE,END,pass=1,errors=0",pipe.END]:
        raise ValueError("unexpected mixed window terminal")
    return dict(mode=mode, image=image, cases=cases, file_lba=base, poison_lba=poison, boot_vi=boot_vi,
                timing_usable=not fallback, trace_usable=bool(cases) and all(not c["trace"]["problems"] for c in cases))

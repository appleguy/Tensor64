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
POLICIES = ("fixed8", "ready4", "ready4", "fixed8")
PATTERNS = "jjjjcccj"
FEEDBACK_NAMES = tuple(f"w{i:02d}" for i in range(32))
FEEDBACK_OBSERVE = 2150000
FEEDBACK_WINDOW = ("MIX,WINDOW_PLAN,arms=w00..w31,jobs=1..8,bands=32,fragments=43,"
                   "band_bytes=52224,poll_us=50,control=0x0b,second=1610483,observe=2150000")
FEEDBACK_PLAN = ("MIX,FEEDBACK_PLAN,blocks=fixed8/ready4/ready4/fixed8,sequence=jjjjcccj,"
                 "windows=32,initial=8,clean=0,probe=4,cart=0x03700000")
PRICED_TARGETS = (2150000, 2000000, 2252109) + (2000000,)*7
PRICED_NAMES = tuple(f"w{i:02d}" for i in range(4*len(PRICED_TARGETS)))
PRICED_WINDOW = ("MIX,WINDOW_PLAN,arms=w00..w39,jobs=6..8,bands=32,fragments=43,"
                 "band_bytes=52224,poll_us=50,control=0x0b,second=1350000,"
                 "observe=2150000/2000000/2252109/2000000x7")
PRICED_PLAN = ("MIX,FEEDBACK_PLAN,blocks=fixed8/priced/priced/fixed8,sequence=jjjjjjjjjj,"
               "windows=40,initial=8,clean=0,strikes=0,probe=4,cart=0x03700000")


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


def _pages(rows, name, base, count, vi=None, *, pattern=None):
    # The feedback guest always poisons and checks eight slots, including the unused suffix.
    slots = 8 if pattern is not None else count
    start = END - PAGE*slots
    if mix._read(rows, "WINDOW_ARM", "jobs cart", name) != dict(jobs=count, cart=start):
        raise ValueError("wrong cart region")
    if vi is not None:
        arm = _vi_row(rows, "VI_ARM", name, "dram", vi["dram"], "target")
        if arm["target"] != vi["target"]:
            raise ValueError("unexpected VI target")
    pages = []
    order = pattern or ("r" if vi is not None else name[0])
    for i, (letter, page) in enumerate(ORDER[order].split()[:count]):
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
    expected = dict(index=0, bytes=PAGE*slots, bad=0, guard=0, ok=1)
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


def _join(item, stamps, pi, vi=None, *, target=OBSERVE, second_target=SECOND):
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
            or not max(first, second_target) <= second <= pi[29]["launch_lo"]
            or not max(done, target) <= observe <= first_poll
            or pi[29]["launch_lo"]-second_target != stamps["second_late"]
            or first_poll-target != stamps["observe_late"]):
        raise ValueError("incorrect PI phase or HEAD timestamp")
    item.update(pi=pi, stage_count=a-b, first_done=first, second_start=pi[29]["launch_lo"],
                second_done=done, observe_late=first_poll-target, second_late=stamps["second_late"],
                first_head=item["polls"][0]["head"], first_sample=first_poll,
                last_sample=item["guest_count"]-item["post_count"])
    if vi is not None:
        gate = vi["gate"]
        before = [(item["origin_count"] - gate[k]) & MASK for k in ("hi","lo")]
        if (not 0 < before[0] < before[1] < 2**31 or
                item["watch"]["vi_in"] != gate["current"] & 1023):
            raise ValueError("VI gate order")
        item["vi"] = vi


def _decision(rows, item, policy, extra=""):
    data = _vi_row(rows, "FEEDBACK", item["case"], "policy", policy,
                   "block position clean issued ready decision_lo decision_hi next_n next_clean ok " + extra)
    lo, hi = ((data.pop(k)-item["origin_count"]) & MASK for k in ("decision_lo", "decision_hi"))
    if not item["guest_count"] <= lo < hi <= item["wall_count"]:
        raise ValueError("feedback decision outside completed list interval")
    return data, lo, hi


def _feedback(rows, item, index, issued, clean):
    """Check the choice against the first legal read, before any later polls."""
    block, pos = divmod(index, 8)
    policy = POLICIES[block]
    ready = item["first_head"]
    data, lo, hi = _decision(rows, item, policy)
    if policy == "fixed8" or ready == 8:
        next_n, next_clean = 8, 0
    elif ready < issued:
        next_n, next_clean = max(1, ready), 0
    else:
        probe, next_clean = divmod(clean + 1, 4)
        next_n = issued + probe
    if data != dict(block=block, position=pos, clean=clean, issued=issued, ready=ready,
                    next_n=next_n, next_clean=next_clean, ok=1):
        raise ValueError(f"{item['case']}: invalid feedback transition")
    item["feedback"] = dict(data, policy=policy, pattern=PATTERNS[pos],
                            decision_lo=lo, decision_hi=hi, decision_count=hi-lo)
    return next_n, next_clean


def _priced_choice(issued, clean, strikes, ready, wait):
    """Keep on a tie. A costly failed probe immediately restores the lower depth."""
    if ready == issued:
        if issued == 8:
            return 8, 0, 0
        return (issued+1, 0, 1) if clean == 3 else (issued, clean+1, 0)
    cut = issued
    if issued == 8 and ready <= 6 and wait > 147456:
        cut = 6
    elif issued == 8 and wait > 65536:
        cut = 7
    elif issued == 7 and wait > 81920:
        cut = 6
    if cut == issued:
        return issued, 0, 0
    return (cut, 0, 0) if strikes else (issued, 0, 1)


def _priced(rows, item, index, issued, clean, strikes):
    block, pos = divmod(index, len(PRICED_TARGETS))
    policy = "priced" if block in (1, 2) else "fixed8"
    data, lo, hi = _decision(rows, item, policy, "strikes wait target next_strikes")
    ready = item["first_head"]
    wait = item["guest_count"] - item["polls"][0]["hi"]
    choice = (8, 0, 0) if policy == "fixed8" else _priced_choice(issued, clean, strikes, ready, wait)
    n, c, s = choice
    if data != dict(block=block, position=pos, clean=clean, strikes=strikes, issued=issued,
                    target=PRICED_TARGETS[pos], ready=ready, wait=wait, next_n=n,
                    next_clean=c, next_strikes=s, ok=1):
        raise ValueError(f"{item['case']}: invalid priced decision or elapsed wait")
    item["feedback"] = dict(data, policy=policy, pattern="j",
                            decision_lo=lo, decision_hi=hi, decision_count=hi-lo)
    return choice


def verify(lines, *, video=False, origin_test=False, feedback=False, priced=False):
    rows = deque(lines)
    image = pipe._read(deque([engine._pop(rows).split(",")]), "IMAGE", "mode boot tuned fast_raw trace_raw ok")
    plan = PRICED_WINDOW if priced else FEEDBACK_WINDOW if feedback else VI_PLAN if video else PLAN
    if ((image["boot"], image["tuned"], image["ok"]) != (0x03071240, 0x000f0028, 1)
            or engine._pop(rows) != plan
            or (feedback and engine._pop(rows) != FEEDBACK_PLAN)
            or (priced and engine._pop(rows) != PRICED_PLAN)):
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
    names = PRICED_NAMES if priced else FEEDBACK_NAMES if feedback else VI_NAMES if video else NAMES
    for i, name in enumerate(() if fallback else names):
        vi = dict(dram="high" if name.startswith("high") else "low",
                  target=196 if "196" in name else 430) if video else None
        if origin_test:
            vi["origin_test"] = True
        pattern = None
        if priced:
            if i % len(PRICED_TARGETS) == 0:
                n, clean, strikes = 8, 0, 0
            pattern = "j"
        elif feedback:
            if i % 8 == 0:
                n, clean = 8, 0
            pattern = PATTERNS[i % 8]
        else:
            n = 8 if video else int(name[1])
        pages, source = _pages(rows, name, base, n, vi, pattern=pattern)
        if poison is not None and source != poison:
            raise ValueError("inconsistent poison")
        poison = source
        stamps, pi = _trains(rows, name, vi)
        item = mix._activity(rows, name, i, n)
        profile = pipe._profile(deque([engine._pop(rows).split(",")]), image, i)
        if profile["fast_end"] != item["fast"]:
            raise ValueError("inconsistent FAST state")
        target = (PRICED_TARGETS[i % len(PRICED_TARGETS)] if priced
                  else FEEDBACK_OBSERVE if feedback else OBSERVE)
        _join(item, stamps, pi, vi, target=target, second_target=1350000 if priced else SECOND)
        if priced:
            n, clean, strikes = _priced(rows, item, i, n, clean, strikes)
        elif feedback:
            n, clean = _feedback(rows, item, i, n, clean)
        item.update(pages=pages, profile=profile)
        cases.append(item)
    mode = image["mode"]
    if list(rows) != [f"MIX,END,mode={mode},cases={len(cases)},errors=0", "Q8PIPE,END,pass=1,errors=0",pipe.END]:
        raise ValueError("unexpected mixed window terminal")
    return dict(mode=mode, image=image, cases=cases, file_lba=base, poison_lba=poison, boot_vi=boot_vi,
                timing_usable=not fallback, trace_usable=bool(cases) and all(not c["trace"]["problems"] for c in cases))

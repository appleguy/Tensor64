"""Independent Image C SD lists alongside a retimed dense PI head."""
from collections import deque
from statistics import mean

import q8_pipe_log as pipe
import q8_sd_engine as engine
import q8_sd_stream as stream
from sc64_trace import MASK, fields, uint

ARMS = ("serial0", "overlap1", "overlap2", "serial3")
PLAN = "MIX,PLAN,arms=" + "/".join(ARMS) + ",jobs=33,poll_us=50,control=0x0b"
TILES = "Q8PIPE,TILE_PLAN,order=retimed/retimed/retimed/retimed" + pipe.TILE_FIELDS
CART = (0x02000000, 0x02140000, 0x02280000)
OFFSETS = (4896, 7344, 4896)
SECTORS = 2448
JOBS = 33
BANK_ARMS = ("s3_0", "d3_1", "d4_2", "s4_3", "s4_4", "d4_5", "d3_6", "s3_7")
BANK_PLAN = ("MIX,BANK_PLAN,arms=" + "/".join(BANK_ARMS) +
             ",jobs=39/51,poll_us=50,control=0x0b")
BANK_TILES = "Q8PIPE,TILE_PLAN,order=" + "/".join(["retimed"]*8) + pipe.TILE_FIELDS
BANK_CART = (0x00800000, 0x00940000, 0x00a80000)
CUTS = {3: (256, 256, 69), 4: (194, 193, 121, 73)}


def _read(rows, tag, keys, name=None):
    raw = engine._pop(rows).split(",")
    data = fields(raw[2:])
    if (raw[:2] != ["MIX", tag] or data.pop("case", None) != name or set(data) != set(keys.split())):
        raise ValueError(f"unexpected MIX {tag} for {name}")
    return {k: uint(v, 32) for k, v in data.items()}


def _windows(rows, carts):
    windows = []
    for i, (offset, cart) in enumerate(zip(OFFSETS, carts)):
        r = _read(rows, "WINDOW", "index file_sector lba cart sectors")
        if (i, offset, cart, SECTORS) != (r["index"], r["file_sector"], r["cart"], r["sectors"]):
            raise ValueError("incorrect SD file window or scratch range")
        base = windows[0]["lba"]-OFFSETS[0] if windows else r["lba"]-offset
        if base <= 0 or r["lba"] != base+offset or r["lba"]+SECTORS > 2**32:
            raise ValueError("inconsistent contiguous file windows")
        windows.append(r)
    return windows


def _bytes(rows, name, windows, poisons):
    for tag in ("PREFILL", "CHECK"):
        for i, w in enumerate(windows):
            keys = "index bytes bad guard ok" + (" source_lba" if tag == "PREFILL" else "")
            r = _read(rows, tag, keys, name)
            if (r["index"], r["bytes"], r["bad"], r["guard"], r["ok"]) != (i, SECTORS*512, 0, 0, 1):
                raise ValueError(f"{name}: failed SD payload or guard")
            if tag == "PREFILL":
                delta = r["source_lba"]-w["lba"]
                if (not 1 <= delta <= SECTORS-128 or not delta % 128
                        or poisons.setdefault(w["lba"], delta) != delta):
                    raise ValueError(f"{name}: invalid repeated poison source")


def _bank(rows, name):
    """Map the ordered raw jobs to the published list. Both banks use the same file."""
    r = _read(rows, "BANK", "bank parts jobs cart", name)
    bank = 0 if name[0] == "s" else 2
    parts = int(name[1])
    layout = CUTS[parts]*4 + (124,)
    destinations = [base + (bank << 24) for base in BANK_CART]
    if (r["bank"], r["parts"], r["jobs"], r["cart"]) != (
            bank, parts, len(destinations)*len(layout), destinations[0]):
        raise ValueError(f"{name}: changed SDRAM bank, cut or list length")
    return dict(r, destinations=destinations, sectors_per_window=layout)


def _activity(rows, name, number, jobs, *, profile=stream._watch_profile):
    c = _read(rows, "CASE", "pass start post_lo post_hi guest_done head_lo head_hi end total fast ok", name)
    pipe._duration(c)
    trace = _read(rows, "TRACE", "vi_in vi_out stable clear reg fast_sampled fast_ok dumped", name)
    p = _read(rows, "POLLS", "total retained head", name)
    origin, end = c["start"], c["total"]
    post = (c["post_hi"]-origin) & MASK
    if (c["pass"] != number or c["ok"] != 1 or c["post_lo"] != origin or not 0 < post < end
            or c["head_hi"] != c["guest_done"] or c["fast"] & ~31 != 0x5b060000
            or max(trace["vi_in"], trace["vi_out"]) >= 1024
            or any(trace[k] != 1 for k in ("stable", "clear", "fast_sampled", "fast_ok", "dumped"))
            or p["head"] != jobs or not 1 <= p["retained"] <= jobs+1 or p["total"] < p["retained"]):
        raise ValueError(f"{name}: invalid list post, recorder state or completion")
    head, prior, previous = 0, -1, post
    visits, lows, highs = [], [], []
    for i in range(p["retained"]):
        poll = _read(rows, "POLL", "index lo hi status head", name)
        lo, hi = ((poll[k]-origin) & MASK for k in ("lo", "hi"))
        seen, idx, status = poll["head"], poll["index"], poll["status"]
        if ((not i and idx) or not prior < idx < p["total"] or not previous <= lo < hi <= end
                or (i and lo-previous < 2343*(idx-prior)) or status >> 28 != 8 or status & 63 != jobs
                or (status >> 16) & 63 != seen or not head <= seen <= jobs or (i and head == seen)
                or (seen == jobs and status & 0x8000) or (seen == jobs) != (i+1 == p["retained"])):
            raise ValueError(f"{name}: invalid retained HEAD observation")
        lows.extend([lo]*(seen-head))
        highs.extend([hi]*(seen-head))
        visits.append(dict(poll, lo=lo, hi=hi))
        prior, previous, head = idx, hi, seen
    if prior+1 != p["total"] or (poll["lo"], poll["hi"]) != (c["head_lo"], c["head_hi"]):
        raise ValueError(f"{name}: missing terminal HEAD read")
    marks = [engine._pop(rows), engine._pop(rows)]
    first, last = (engine._mark(row, name, tag) for row, tag in zip(marks, engine.TAGS))
    a, b = ((origin-t) & MASK for t in first)
    x, y = ((t-origin) & MASK for t in last)
    if not 2**31 > a > b > 0 or not end <= x < y < 2**31:
        raise ValueError(f"{name}: marker order")
    item = dict(case=name, arm="serial" if name.startswith("serial") else "overlap",
                origin_count=origin, wall_count=end, post_count=post, guest_count=previous,
                first_poll=visits[0]["lo"], poll_total=p["total"], polls=visits,
                observed_lo_ticks=lows, observed_ticks=highs, fast=c["fast"], watch=trace,
                min_words=None if c["fast"] & 31 == 31 else c["fast"] & 31)
    item["trace"] = engine._trace(rows, marks, dict(trace, case=name, start=origin),
                                  item, profile, control=0x0b)
    return item


def _combine(item, dense):
    start = (dense["start"]-item["origin_count"]) & MASK
    finish = start+dense["total"]
    release = item["guest_count"]
    if (not item["post_count"] <= start < finish <= item["wall_count"] or
            dense["profile"]["fast_end"] != item["fast"] or
            (item["arm"] == "serial" and release > start) or
            (item["arm"] == "overlap" and item["first_poll"] < finish)):
        raise ValueError("SD poll overlaps dense work or profile state changed")
    item.update(dense=dense, dense_start=start, dense_end=finish, dense_count=dense["total"],
                hits=dense["counts"]["hits"], misses=dense["counts"]["misses"],
                busy_bands=[r["band"] for r in dense["probes"] if r["result"] == "busy"],
                late_suffixes=dense["counts"]["busy_suffix"],
                after_dense=item["wall_count"]-finish,
                after_both=item["wall_count"]-max(finish, release))
    if not item["trace"]["problems"]:
        raw = item["trace"]["jobs"][-1]
        item.update(raw_end=raw["endpoint_count"], observation_tail=raw["observation_tail_count"])


def _summary(cases, traced, banks):
    result = {}
    keys = "wall_count dense_count post_count guest_count first_poll poll_total hits misses late_suffixes after_dense after_both"
    labels = ("s3", "d3", "s4", "d4") if banks else ("serial", "overlap")
    for label in labels:
        group = [c for c in cases if (c["case"][:2] if banks else c["arm"]) == label]
        summary = result[label] = {k: mean(c[k] for c in group) for k in keys.split()}
        if traced:
            for k in ("raw_end", "observation_tail"):
                for i, suffix in enumerate(("_lo", "_hi")):
                    summary[k+suffix] = mean(c[k][i] for c in group)
    if banks:
        return result
    first, second = result["serial"], result["overlap"]
    result["wall_saved"] = first["wall_count"]-second["wall_count"]
    result["dense_penalty"] = second["dense_count"]-first["dense_count"]
    result["guest_shift"] = second["guest_count"]-first["guest_count"]
    if traced:
        result.update(raw_shift_lo=second["raw_end_lo"]-first["raw_end_hi"],
                      raw_shift_hi=second["raw_end_hi"]-first["raw_end_lo"])
    return result


def verify(lines, *, banks=False):
    rows = deque(lines)
    prefix = deque()
    while rows and rows[0].startswith(("Q8,", "Q8PIPE,")):
        prefix.append(rows.popleft().split(","))
    if engine._pop(rows) != (BANK_PLAN if banks else PLAN):
        raise ValueError("missing mixed plan")
    reason = None
    if banks and rows and rows[0] == "MIX,HOST_PLAN,windows=3,jobs=39/51,sectors=7344,ok=1":
        rows.popleft()
        if not rows or rows[0] != "MIX,UNSUPPORTED,reason=host_fixture":
            raise ValueError("host plan must not carry physical timing")
    if rows and rows[0].startswith("MIX,UNSUPPORTED,reason="):
        reason = rows.popleft().split("=", 1)[1]
        if not reason or "," in reason:
            raise ValueError("invalid fallback reason")
    windows = [] if reason else _windows(rows, BANK_CART if banks else CART)
    for _ in range(3):
        prefix.append(engine._pop(rows).split(","))
    image, prep, board = pipe._header(prefix, tuned=True, dense=True, n=64,
                                      tile_plan=BANK_TILES if banks else TILES, lean=True)
    if (prefix or (board["slot_a"], board["slot_b"]) != (0x2f800, 0x4a000)
            or (not reason and image["mode"] != "image_c")):
        raise ValueError("wrong mixed pipeline layout or image")
    cases, poisons = [], {}
    arms = BANK_ARMS if banks else ARMS
    for number, name in enumerate(arms):
        if not reason:
            layout = _bank(rows, name) if banks else None
            _bytes(rows, name, windows, poisons)
            item = _activity(rows, name, number, layout["jobs"] if banks else JOBS)
            if banks:
                item["layout"] = layout
        block = deque()
        while rows and rows[0].startswith("Q8PIPE,"):
            row = rows.popleft().split(",")
            block.append(row)
            if row[1] == "CHECK":
                break
        profile = pipe._profile(block, image, number)
        dense = pipe._case(block, number, "retimed", True, 64, True, True)
        dense["profile"] = profile
        if block:
            raise ValueError("unexpected dense case suffix")
        if reason:
            cases.append(dict(case=name, dense=dense))
        else:
            _combine(item, dense)
            cases.append(item)
    mode = "fallback" if reason else "image_c"
    if list(rows) != [f"MIX,END,mode={mode},cases={0 if reason else len(arms)},errors=0",
                      "Q8PIPE,END,pass=1,errors=0", pipe.END]:
        raise ValueError("missing or duplicate mixed terminal")
    traced = not reason and all(not c["trace"]["problems"] for c in cases)
    result = dict(mode=mode, reason=reason, image=image, vector_prep=prep, board=board,
                  windows=windows, poison_sectors=poisons, cases=cases, timing_usable=not reason,
                  trace_usable=traced)
    if not reason:
        result["summary"] = _summary(cases, traced, banks)
    return result

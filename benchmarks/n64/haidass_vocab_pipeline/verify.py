"""Check HVP ROM linkage and exact offline chronology."""
import argparse
import json
import re
from pathlib import Path
from statistics import median

from carrier import payload

ARMS = "sppsspps"
BAND = 66048
CART = 561760
MASK = (1 << 32) - 1


def require(ok, what):
    if not ok:
        raise ValueError(what)


def timing_receipt(log, frozen, mode="fallback"):
    original = frozen["plans"]["held"]["bands"][:10]
    require(len(original) == 10 and original[0] == [39228000, 7284912, 0], "b39 preload")
    pieces = []
    for band, (cart, dest, retired) in enumerate(original[1:], 1):
        cart -= 38666240
        first = min(BAND, 131072 - cart % 131072)
        pieces.append((band, cart, dest, first, retired))
        if first < BAND:
            pieces.append((band, cart + first, dest + first, BAND - first, retired))
    require(len(pieces) == 14, "geometry")
    lines = [ln for ln in log.read_text().splitlines() if ln.startswith("HVP,")]
    rows = iter(lines)

    def read(kind):
        _, actual, *fields = next(rows).split(",")
        require(actual == kind, f"expected {kind}, got {actual}")
        row = dict(f.split("=", 1) for f in fields)
        require(len(row) == len(fields), f"duplicate keys in {kind}")
        return row

    def numbers(row, **wanted):
        require(all(int(row[k], 0) == v for k, v in wanted.items()), f"values {wanted}")

    def oracle(kind, **wanted):
        numbers(read(kind), **wanted, raw_bad=0, score_bad=0, band_bad=0,
                act_bad=0, guard_bad=0, winner=1138, ok=1)

    def endpoints(row, fast, trace):
        observed = tuple(int(row[key], 0) for key, expected in (fast, trace))
        wanted = (fast[1], trace[1])
        require(tuple(word >> 16 for word in observed) == wanted if mode == "image_c"
                else observed == (0, 0), "profile endpoint")

    image = read("IMAGE")
    numbers(image, ok=1, tuned=0x000f0028)
    endpoints(image, ("fast_raw", 0x5b00), ("trace_raw", 0x0800))
    require(image["mode"] == mode, "entry mode")
    boot = read("BOOT")
    require(boot["build"] == "hvp28r2", "build")
    numbers(boot, memory=8388608, schema=2, cases=8)
    plan = read("PLAN")
    require(plan["arms"] == ARMS, "arms")
    numbers(plan, bands=9, ready=10, rows=128, k=512, band=BAND, cart_delta=38666240)
    for p, (band, cart, dest, size, _) in enumerate(pieces):
        numbers(read("CUT"), piece=p, band=band, cart=cart, dest=dest, bytes=size)

    wall = {c: [] for c in "sp"}
    for i, arm in enumerate(ARMS):
        p = read("PROFILE")
        numbers(p, id=i, ok=1)
        require(p["mode"] == mode and p["boot"] == p["restored"] == image["boot"], "profile")
        if mode == "image_c":
            numbers(p, data=0x000f0028)
            endpoints(p, ("fast_on", 0x5b06), ("fast_end", 0x5b06))
            require(int(p["fast_off"], 0) >> 16 == 0x5b00, "active disarm")
        else:
            numbers(p, data=int(image["boot"], 0), fast_on=0, fast_end=0, fast_off=0)
        c = read("CASE")
        numbers(c, id=i, warmup=int(i < 2))
        require(c["arm"] == arm, "arm order")
        origin, elapsed = int(c["wall0"]), int(c["wall"])
        require(((int(c["wall1"]) - origin) & MASK) == elapsed <= int(p["window"]), "wall")

        def times(row, keys, ordered=True):
            values = {k: (int(row[k]) - origin) & MASK for k in keys.split()}
            require(max(values.values()) <= elapsed, "outside wall")
            if ordered:
                require(list(values.values()) == sorted(values.values()), "stamp order")
            return values

        seen = []
        for j in range(14):
            p = read("PI")
            numbers(p, id=i, piece=j)
            s = times(p, "begin len0 len1 idle")
            require(not (int(p["last"], 0) & 7) and not (int(p["first"], 0) & 4), "PI status")
            if int(p["busy_lo"]):
                lo = (int(p["busy_lo"]) - origin) & MASK
                require(s["len1"] <= lo <= s["idle"], "busy lower bound")
            if seen:
                require(seen[-1]["idle"] <= s["begin"], "parallel PI")
            seen.append(s)
        bands = []
        for b in range(9):
            r = read("BAND")
            numbers(r, id=i, band=b)
            r0 = times(r, "ready0 ready1 submit queued flush wait done inv")
            bands.append(r0 | times(r, "f0 f1"))
        for b, s in enumerate(bands):
            require(s["inv"] <= s["f0"], "F before sync and invalidate")
            if b:
                require(bands[b - 1]["inv"] <= s["ready0"] and
                        bands[b - 1]["f1"] <= s["f0"], "consumer order")
            if b < 8:
                nxt = bands[b + 1]
                if arm == "p":
                    require(nxt["flush"] <= s["f0"] <= s["f1"] <= nxt["wait"],
                            "pipeline F outside W epoch")
                else:
                    require(s["f1"] <= nxt["ready0"], "serial F did not retire")
        tail = read("TAIL")
        numbers(tail, id=i)
        t = times(tail, "ready0 ready1")
        require(bands[-1]["f1"] <= t["ready0"] and seen[-1]["idle"] <= t["ready1"], "tail")
        for j, ((b, _, _, _, retired), s) in enumerate(zip(pieces, seen, strict=True)):
            if retired:
                require(bands[retired - 1]["f1"] <= s["begin"], "older scale lease")
            if j == 0 or pieces[j-1][0] != b:
                prior = bands[b - 1]
                require(prior["ready1"] <= s["begin"] <= prior["submit"],
                        "first PI not issued before W")
            if b < 9:
                require(s["idle"] <= bands[b]["ready1"], "W before full input")
        oracle("CHECK", id=i, dots=4096, scores=256)
        if i >= 2:
            wall[arm].append(elapsed)
    handback = read("AUDIT_RESTORE")
    numbers(handback, tuple=int(image["boot"], 0), armed=0, ok=1)
    endpoints(handback, ("fast", 0x5b00), ("trace", 0x0800))
    irq_before, irq_after = (int(handback[k]) for k in ("pi_irq_before", "pi_irq_after"))
    require(handback["mode"] == "boot" and irq_before in (0, 1) and irq_before == irq_after,
            "audit PI interrupt handback")
    require(not ((int(handback["pi_before"], 0) | int(handback["pi_after"], 0)) & 15),
            "audit PI not idle and clear")
    oracle("AUDIT", bands=9, dots=18432, scores=1152)
    end = read("END")
    require(end["mode"] == mode and next(rows, None) is None, "terminal")
    numbers(end, cases=8, errors=0, restored=1)
    return {"cases": 8, "max_hvp_chars": max(map(len, lines)), "mode": mode,
            "audit_handback": handback, "warm_wall_medians_count": {k: median(v) for k, v in wall.items()},
            "checked_timed_raw_words": 8 * 4096, "checked_timed_scores": 8 * 256,
            "audit_raw_words": 18432, "audit_scores": 1152, "pieces": pieces}


def linked(build, control):
    obj = build / "obj"
    rom = (build / "haidass_vocab_pipeline.z64").read_bytes()
    seed = b"".join(payload())
    require(len(rom) == 1228800 and rom.find(seed) == 528384, "ROM placement")
    require(rom[CART:CART + 10 * BAND] == seed[-10 * BAND:], "all linked bytes")
    old = (control / "haidass_vocab_window.z64").read_bytes()
    require(rom[CART:CART + 3 * BAND] == old[CART:CART + 3 * BAND], "same HVW prefix")
    syms = {p[-1]: int(p[0], 16) for line in (obj / "cpu.nm").read_text().splitlines()
            if len(p := line.split()) in (3, 4)}
    rsp = {}
    for section, size in (("text", 976), ("data", 2784)):
        a, b = [syms[f"rsp_gemv_w8_{section}_{tag}"] for tag in ("start", "end")]
        blob = (obj / ("w8." + section)).read_bytes()
        require(len(blob) == b - a == size and a % 16 == 0 and blob in rom, "RSP section")
        require(blob == (control / "obj" / ("w8." + section)).read_bytes(), "changed IMEM/DMEM input")
        rsp[section] = [hex(a), hex(b)]

    listing = (obj / "cpu-full.lst").read_text()
    count_reads = 0
    for name in ("pump", "finish", "submit", "join_w", "main"):
        code = listing.split(f"<{name}>:\n", 1)[1].split("\n\n", 1)[0]
        for line in re.finditer(r"(?m)^.*\bmfc0\b.*c0_count.*(?:\n[^\n]*){4}", code):
            require(line.group().count("nop") == 4, f"Count latency in {name}")
            count_reads += 1
    require(count_reads >= 10 and syms["__bss_end"] < 0x80060000, "linked footprint or counters")
    return {"rom_bytes": len(rom), "payload": [CART, CART + 10 * BAND], "rsp_sections": rsp,
            "checked_count_reads": count_reads, "symbols": {name: hex(syms[name]) for name in
                ("main", "pump", "finish", "submit", "join_w", "__bss_end")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "control", "frozen", "log"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mode", choices=("fallback", "image_c"), default="fallback")
    args = parser.parse_args()
    print(json.dumps(dict(link=linked(args.build, args.control),
                          receipt=timing_receipt(args.log, json.loads(args.frozen.read_text()), args.mode)),
                     indent=2))

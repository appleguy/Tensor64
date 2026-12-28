"""Verify the sealed image and its full Ares receipt without operating a device."""
import argparse
import json
import re
from pathlib import Path
from statistics import median

from carrier import payload

ROM = "haidass_vocab_window.z64"
ARMS = "odggdoodggdo"
ORDER = {"o": (0, 1, 2, 2), "d": (1, 2, 2, 2), "g": (1, 1, 2, 2)}
WIDTHS = {"old": (27552, 38496, 66048), "group": (27552, 53248, 51296)}
BASE, CART, BAND = 7284912, 561760, 66048
MASK = (1 << 32) - 1


def require(ok, why):
    if not ok:
        raise ValueError(why)


def receipt(path):
    lines = [line for line in path.read_text().splitlines() if line.startswith("HVW,")]
    rows = iter(lines)

    def read(kind):
        prefix, actual, *fields = next(rows).split(",")
        require(prefix == "HVW" and actual == kind, f"expected {kind}, got {actual}")
        result = dict(field.split("=", 1) for field in fields)
        require(len(result) == len(fields), "duplicate keys")
        return result

    image = read("IMAGE")
    require(image["mode"] == "fallback" and image["ok"] == "1", "fallback entry")
    require(read("BOOT") == dict(build="hvw28r1", memory="8388608", schema="1", cases="12"), "boot")
    require(read("PLAN") == dict(arms=ARMS, rows="128", k="512", band=str(BAND),
                                 preload=str(BASE), cart_delta="38666240"), "plan")
    for mode, widths in WIDTHS.items():
        off = BAND
        for p, n in enumerate(widths):
            require(read("CUT") == dict(mode=mode, piece=str(p), cart=str(CART + off),
                                        dest=str(BASE + off), bytes=str(n)), "cut")
            require((CART + off) % 131072 + n <= 131072, "cart seam")
            off += n
        require(off == 3 * BAND, "cut extent")

    summary = {arm: [] for arm in ORDER}
    for i, arm in enumerate(ARMS):
        prof = read("PROFILE")
        case = read("CASE")
        require(prof["id"] == case["id"] == str(i), "case id")
        require(prof["mode"] == "fallback" and prof["ok"] == "1" and
                prof["boot"] == prof["data"] == prof["restored"] == image["boot"] and
                all(int(prof[k], 0) == 0 for k in ("fast_on", "fast_end", "fast_off")), "profile")
        require(case["arm"] == arm and int(case["warmup"]) == (i < 3), "arm")
        origin = int(case["wall0"])
        wall = int(case["wall"])
        require((int(case["wall1"]) - origin) & MASK == wall <= int(prof["window"]),
                "wall closure")

        def elapsed(row, keys):
            return tuple((int(row[k]) - origin) & MASK for k in keys.split())

        spans = []
        for j in range(3):
            p = read("PI")
            require(p["id"] == str(i) and p["piece"] == str(j), "piece id")
            s = elapsed(p, "begin len0 len1 join0 idle")
            require(s == tuple(sorted(s)) and s[-1] <= wall, "PI stamp order")
            require((not spans and s[0] == 0) or (spans and s[0] >= spans[-1][-1]), "PI reuse")
            first, last = int(p["first"], 0), int(p["last"], 0)
            require(not (first & 4 or last & 7), "PI status")
            if int(p["busy_lo"]):
                lo, = elapsed(p, "busy_lo")
                require(first & 3 and s[-2] <= lo <= s[-1], "last busy")
            spans.append(s)
        tasks = []
        for b in range(2):
            for kind, keys in (("W", "begin queued flush done end"), ("F", "begin end")):
                row = read(kind)
                require(row["band"] == str(b) and row["id"] == str(i), "work id")
                task = elapsed(row, keys)
                wire = spans[ORDER[arm][len(tasks)]]
                require(task == tuple(sorted(task)) and wire[2] <= task[0] <= task[-1] <= wire[3],
                        "work out of fence")
                require(not tasks or task[0] >= tasks[-1][-1], "CPU work overlap")
                tasks.append(task)
        checks = dict(id=str(i), dots="4096", scores="256", raw_bad="0", score_bad="0",
                      band_bad="0", act_bad="0", guard_bad="0", winner="146", ok="1")
        require(read("CHECK") == checks, "oracle")
        if i >= 3:
            summary[arm].append(dict(wall=wall, w=[t[-1]-t[0] for t in tasks[::2]],
                                     f=[t[-1]-t[0] for t in tasks[1::2]]))
    require(read("END") == dict(mode="fallback", cases="12", errors="0", restored="1"), "terminal")
    require(next(rows, None) is None, "extra HVW records")
    return {"cases": 12, "dot_words": 12 * 4096, "scores": 12 * 256,
            "max_hvw_row": max(map(len, lines)), "emulated_only": True,
            "warm_wall_median": {arm: median(r["wall"] for r in rs) for arm, rs in summary.items()},
            "warm_samples": summary}


def linked(build):
    rom = (build / ROM).read_bytes()
    require(len(rom) == 770048 and rom[:4] == bytes.fromhex("80371240"), "ROM envelope")
    carrier = b"".join(payload())
    require(rom.find(carrier) == 0x81000 and rom[CART:CART+3*BAND] == carrier[-3*BAND:],
            "ROM carrier placement")
    obj = build / "obj"
    symbols = {}
    for line in (obj / "cpu.nm").read_text().splitlines():
        parts = line.split()
        if len(parts) in (3, 4):
            symbols[parts[-1]] = int(parts[0], 16)
    require(symbols["__bss_end"] < 0x80060000, "guest versus held ring")
    overlay = {}
    for name, size in (("text", 976), ("data", 2784)):
        start, end = (symbols[f"rsp_gemv_w8_{name}_{key}"] for key in ("start", "end"))
        words = (obj / f"w8.{name}").read_bytes()
        require(start % 16 == 0 and end - start == len(words) == size and words in rom,
                "overlay linkage")
        overlay[name] = [hex(start), hex(end)]
    listing = (obj / "cpu-full.lst").read_text()
    issue = listing.split("<issue>:\n", 1)[1].split("\n\n", 1)[0]
    require(len(re.findall(r"\bmfc0\b", issue)) == 3, "PI issue Count reads")
    for line in re.finditer(r"(?m)^.*\bmfc0\b.*(?:\n[^\n]*){4}", issue):
        require(line.group().count("nop") == 4, "Count latency gap")
    return {"rom_bytes": len(rom), "carrier_start": 0x81000, "payload_start": CART,
            "payload_end": CART + 3 * BAND, "overlay": overlay,
            "symbols": {name: hex(symbols[name]) for name in
                        ("main", "issue", "drain", "w8_band", "finish", "__bss_end")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(json.dumps(dict(link=linked(args.build), ares=receipt(args.log)), indent=2))

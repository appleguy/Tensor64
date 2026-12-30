"""Mixed V6 issue. Both arms roll SD with serial bypass PI. Only resident PI changes."""
import re

try:
    from tinybrain_joint_ring_log import _validate as ring
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    ring = run_path(str(Path(__file__).with_name("joint_ring_receipt.py")))["_validate"]


HALF = (0, 3, 6, 9, 10, 11)
FIELDS = {
    "DCACHE": "i slot calls bytes indexed ticks",
    "SCALE": "i slot full q4 d4 d6 v h t",
    "IMEM": "i id load reuse ticks",
    "IMEM_END": "i drain hash",
    "XPI": "i pi overlap join use release slot0 slot1 bytes gate down_q4 down_half",
}


def _read(rows, name):
    row = next(rows, "").split(",")
    keys = FIELDS[name].split()
    if row[1:2] != [name] or len(row) != len(keys)+2:
        raise ValueError(f"missing or misplaced {name}")
    data = {}
    for key, field in zip(keys, row[2:]):
        label, _, value = field.partition("=")
        fmt = "[0-9a-f]{8}" if key == "hash" else "[0-9]+"
        if label != key or not re.fullmatch(fmt, value):
            raise ValueError(f"invalid {name} {key}")
        data[key] = value if key == "hash" else int(value)
    return data


def _tile_cache(exp):
    """Replay sparse cache histories for the two-tile, planned split build."""
    # Every cold planned packet resets primary and skips SCALE. Native
    # scratch also resets primary before each attention and expert wave.
    # Secondary is continuous across waves, ending on layer 11 HALF down.
    runs = [0, 0]
    batches = [0, 0]
    for layer, used, fill in zip(exp["layers"], exp["used"], exp["fill"], strict=True):
        half = int(layer in HALF)
        fresh = True
        while used:
            bit = used & -used
            used ^= bit
            if fill & bit:
                fresh = True
            else:
                runs[half] += fresh
                batches[half] += 1
                fresh = False
    # Hot QKVO contributes 156 Q4 and 24 V per slot. Slot zero loses
    # eleven final O packets and one V before the cold O of layer 11.
    gu = 8 * sum(batches)
    d4, d6 = (6 * count for count in batches)
    return [(12 + sum(runs), 145 + gu, d4 - runs[0], d6 - runs[1], 23, 0, 0),
            (1, 156 + gu, d4, d6 - 1, 24, 0, 0)]


def _cache(p, landings=2, *, transition=False, head_only=False, native_retained=False):
    """Count previous occupants. Scratch invalidates only the primary history."""
    i = p["i"]
    if not i:
        return [(0,)*7, (0,)*7]
    exp = p["resident_expert"]
    if i == 1 and "layers" in exp:
        return _tile_cache(exp)
    if landings == 1 or transition:
        # Native scratch clears the previous shape after each layer's O and
        # last down, and before the first projection. In the probe, B first
        # receives a full head band on decode 1 and carries it across decodes.
        second = transition and i > 1
        primary = (25, 16*p["mix"]["batches"]+336-12,
                   p["projection"]["d4"]-6, p["projection"]["d6"]-6, 48, 307-int(second), 0)
        if head_only and i > 1:
            # B receives odd head bands only, including the short final band.
            if native_retained:
                # Only embedding still clears primary provenance. Otherwise
                # each layer's last O and last down carry into the next use.
                full, q4, d4, d6, v, h, tail = primary
                primary = (full-24, q4+12, d4+6, d6+6, v, h, tail)
            return [(*primary[:5], 153, 0), (int(i == 2), 0, 0, 0, 0, 153, int(i > 2))]
        secondary = (int(second and i == 2), 0, 0, 0, 0, int(second and i > 2), 0)
        return [primary, secondary]
    # Cold fills stay on primary. All bypass and warm hits alternate.
    halves = [0, 0]
    for layer, (used, fill) in enumerate(zip(exp["used"], exp["fill"])):
        halves[int(layer in HALF)] += (used & ~fill).bit_count()
    gu = 8*sum(halves)
    if "prefix" in exp:
        # Cold prefix fills remain on primary. Their transient down
        # suffix uses the same alternating landings as other misses.
        for layer, (fill, prefix) in enumerate(zip(exp["fill"], exp["prefix"], strict=True)):
            halves[int(layer in HALF)] += (fill & prefix).bit_count()
    d4, d6 = (6*n for n in halves)
    warm = i > 1
    factor = 1 if warm else 2
    # Primary loses 12 last O packets, 12 last down packets and one head
    # across scratch boundaries. Secondary carries prefill's last HALF
    # down into decode 1, then the 72-row head tail into later decodes.
    primary = (25, 16*p["mix"]["batches"]-gu+168*factor-12,
               p["projection"]["d4"]-d4-6, p["projection"]["d6"]-d6-6,
               24*factor, 307 if not warm else 153, 0)
    secondary = (int(i == 1), gu+168*warm, d4, d6-int(i == 1)+int(i == 2),
                 24*warm, 153*warm, int(i > 2))
    return [primary, secondary]


def _traffic(p, landings=2, *, transition=False, head_only=False):
    secondary = size = 0
    if head_only and p["i"] > 1:
        secondary, size = 154, 153*65536+45568
    elif transition:
        if p["i"] > 1:
            secondary, size = 1, 65536
    elif p["i"] and landings == 2:
        e = p["resident_expert"]
        secondary = (e["hits"]+e["bypass"])//2
        size = (e["hit_bytes"]+e["bypass_bytes"])//2
        if p["i"] == 1 and "layers" in e:
            secondary += p["resident_attention"]["hits"]//2
            size += p["resident_attention"]["hit_bytes"]//2
        if p["i"] > 1:
            secondary += 192+154
            size += 12140544//2+153*65536+45568
    return [(p["direct_calls"]-secondary, p["direct_bytes"]-size),
            (secondary, size), (p["copies"], p["pi_bytes"]-p["direct_bytes"])]


def _program(waves, prefill, *, prompt=23, q6_down=False, tiles=()):
    """Replay mask 63. The upper scan program never replaces the low tag."""
    digest = drains = low = 0
    counts = {page: [0, 0] for page in (2, 3, 4, 5, 8)}

    if q6_down:
        # Signed HALF down and the tied head share page 3, with drains between epochs.
        del counts[2]

    def event(page, action, role=8):
        nonlocal digest
        digest = ((digest * 16777619) ^ (page | action << 4 | role << 8)) & 0xffffffff
        if action != 2:
            counts[page][1-action] += 1

    def project(page, role, count):
        nonlocal low
        for _ in range(count):
            event(page, int(page != low), role)
            low = page

    def drain():
        nonlocal low, drains
        event(low, 2)
        low = 0
        drains += 1

    positions = prompt if prefill else 1
    for w in waves:
        if prefill and tiles:
            positions = tiles[w["tile"]]
        layer = w["layer"]
        outputs = 1 if layer == 11 else positions
        for page, role, count in ((8, 0, 12*outputs), (8, 1, 4*positions),
                                  (4, 6, 4*positions), (8, 2, 12*outputs)):
            project(page, role, count)
            drain()
        for fan in w["fanout"]:
            if not fan:
                continue
            for _ in range(8):
                project(8, 3, fan)
                project(8, 4, fan)
            drain()
            if layer in HALF:
                project(3 if q6_down else 2, 7, 12*fan)
            else:
                project(8, 5, 12*fan)
            drain()
        if prefill and tiles and w["tile"] == 0 and layer == 10:
            # Last layer of the first tile prepares Q for K but issues
            # only K and V. O and the router first run on the last tile.
            for page, role in ((8, 1), (4, 6)):
                project(page, role, 4 * positions)
                drain()
    event(5, 1)
    for i in range(1, 309):
        project(3, 8, 1)
        if i % 8 == 0 or i == 308:
            event(5, 0)
    drain()
    return counts, drains, f"{digest:08x}"


def _bind(result, rows, active, *, landings=2, prompt=23, q6_down=False, tiles=(),
          transition=False, head_only=False, native_retained=False):
    phases = result["phases"]
    for p in phases:
        p["dcache"] = []
        for slot, (calls, size) in enumerate(_traffic(p, landings, transition=transition, head_only=head_only)):
            b = _read(rows, "DCACHE")
            if ((b["i"], b["slot"], b["calls"], b["bytes"]) != (p["i"], slot, calls, size)
                    or (not calls and b["ticks"]) or (slot == 2 and b["indexed"])):
                raise ValueError("DCACHE landing demand")
            p["dcache"].append(b)
        if sum(b["ticks"] for b in p["dcache"]) != p["rail"]["cache"]:
            raise ValueError("DCACHE phase clocks")
    for p in phases:
        p["scale"] = []
        for slot, counts in enumerate(_cache(p, landings, transition=transition,
                                             head_only=head_only, native_retained=native_retained)):
            s = _read(rows, "SCALE")
            b = p["dcache"][slot]
            planned = 0
            if tiles and p["i"] == 1 and slot == 0:
                planned = sum(p[group]["fills"] for group in
                              ("resident", "resident_attention", "resident_expert"))
            if (tuple(s.values()) != (p["i"], slot, *counts) or
                    counts[0] != b["indexed"] or sum(counts) + planned != b["calls"]):
                raise ValueError("SCALE previous shape or indexed count")
            s["visits"] = sum(x*y for x,y in zip(counts, (512,48,32,16,192,39,27)))
            p["scale"].append(s)
    for p in phases[1:]:
        i = p["i"]
        waves = [w for w in result["waves"] if w["phase"] == i]
        counts, drains, digest = _program(waves, i == 1, prompt=prompt, q6_down=q6_down, tiles=tiles)
        p["imem"] = []
        for page, (load, reuse) in counts.items():
            row = _read(rows, "IMEM")
            if (tuple(row.values())[:4] != (i, page, load, reuse) or not row["ticks"]):
                raise ValueError("IMEM role schedule")
            p["imem"].append(row)
        end = _read(rows, "IMEM_END")
        if (tuple(end.values()) != (i, drains, digest)
                or sum(r["ticks"] for r in p["imem"]) > p["ticks"]):
            raise ValueError("IMEM order, drain or clock mismatch")
        p["imem_end"] = end
    for p in phases[1:]:
        x = _read(rows, "XPI")
        exp = p["resident_expert"]
        hits = exp["hit"]
        prefix = exp.get("prefix", [0]*len(hits))
        gate = sum(m.bit_count() for m in hits)
        down = [(m & ~prefix[j]).bit_count() for j, m in enumerate(hits)]
        half = sum(n for layer, n in zip(exp.get("layers", range(len(hits))), down, strict=True)
                   if layer in HALF)
        q4 = sum(down)-half
        total = 16*gate + 12*(q4+half)
        alternate = total//2 if landings == 2 and not transition else 0
        expected = (p["i"], total, 15*gate+11*(q4+half) if active else 0, total, total, total,
                    total-alternate, alternate, exp["hit_bytes"], 16*gate, 12*q4, 12*half)
        if tuple(x.values()) != expected:
            raise ValueError("XPI resident schedule")
        p["xpi"] = x
    if next(rows, None) is not None:
        raise ValueError("extra mixed issue rows")
    return result


def validate(lines, *, physical=True, active=True):
    # TBMX belongs to tinybrain-packed-max. Never infer the arm from text.
    tag = "TBMS" if active else "TBMC"
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [r.strip() for r in lines if r.startswith("TB") and r[4:5] == ","]
    if any(not r.startswith(tag+",") for r in rows):
        raise ValueError("foreign mixed issue tag")
    first = next((i for i,r in enumerate(rows) if r.startswith(tag+",DCACHE,")), -1)
    end = len(rows)-3
    if not 0 < first < end or not rows[first-1].startswith(tag+",RPI,"):
        raise ValueError("expected mixed issue rows after RPI")
    result = ring(rows[:first]+rows[end:], physical, tag, tag.encode().hex(),
                  rolling=True, early_pi=False)
    return _bind(result, iter(rows[first:end]), active)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1

"""TBLS ordinary multi-slot receipts. Stream after the TBRQ decoder."""
import re

try:
    from tinybrain_staged_resident_attention_log import validate as attention
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    attention = run_path(str(Path(__file__).with_name("resident_attention_receipt.py")))["validate"]


HALF = (0, 3, 6, 9, 10, 11)
LAYERS, EMPTY = 12, 24
QUOTAS = (3, 3, 3, 3, 2, 2, 3, 2, 2, 3, 3, 3)
FIELDS = ("fills", "hits", "bypass", "fill_bytes", "hit_bytes", "bypass_bytes")
EXP = re.compile(r"TBLS,EXP,i=([0-9]|1[0-2])" + "".join(f",{key}=([0-9]+)" for key in FIELDS))
WAVE = re.compile(
    r"TBLS,WAVE,i=([1-9]|1[0-2]),(?:tile=([01]),)?l=([0-9]+),q=([0-9]|1[0-9]|2[0-4]),"
    r"prior=([0-9a-o]{4,24}),next=([0-9a-o]{4,24}),fan=([0-9a-w]{24})")


def decode_wave(line, phase, layer, prior, *, fixed=False, quotas=QUOTAS, exchange=(), prompt=23,
                tile=None):
    m = WAVE.fullmatch(line)
    if (not m or (int(m[1]), int(m[3])) != (phase, layer)
            or m[2] != (None if tile is None else str(tile))):
        raise ValueError("expert slots: malformed or out-of-order WAVE")
    q = int(m[4])
    old, new, fan = ([int(c, 36) for c in field] for field in m.groups()[4:])
    width = max(4, max(quotas))
    if (old != prior or len(old) != width or q != quotas[layer]
            or len(new) != width or new[q:] != [EMPTY]*(width-q)):
        raise ValueError("expert slots: stale carry, slot count or padding")
    positions = prompt if phase == 1 and layer < 11 else 1
    if max(fan) > positions or sum(fan) != positions * 4:
        raise ValueError("expert slots: invalid fanout")
    # Hits always refer to previously published identities, never a current fill.
    demand = {e for e, n in enumerate(fan) if n}
    carried = demand.intersection(old)
    expected = old[:]
    missing = sorted(demand - carried, key=lambda e: (-fan[e], e))
    # The second tile uses the first tile's assignments, even on a miss.
    # Only the predicting tile visits the final layer's experts.
    if not fixed or (phase == 1 and (tile != 1 or layer == LAYERS-1)):
        vacant = (j for j in range(q) if old[j] not in carried)
        for j, e in zip(vacant, missing):
            expected[j] = e
    elif phase > 1 and exchange and missing:
        # The linked rank order permits one idle victim at most. Keep every
        # demanded prior in place even when a higher-fanout miss exists.
        for rank in exchange[layer]:
            if rank < q and old[rank] != EMPTY and old[rank] not in carried:
                expected[rank] = missing[0]
                break
    if new != expected:
        raise ValueError("expert slots: next slots disagree with demand and carry")
    used = sum(1 << e for e in demand)
    pin = sum(1 << e for e in new if e != EMPTY)
    hit = sum(1 << e for e in carried)
    fill = (used & pin) & ~hit
    return dict(phase=phase, layer=layer, quota=q, prior=old, next=new, fanout=fan,
                pin=pin, used=used, hit=hit, fill=fill, bypass=used & ~pin)


def _reconcile(p, counters, waves, prefix_ranks=()):
    expected = dict.fromkeys(FIELDS, 0)
    d4 = d6 = 0
    for w in waves:
        n = w["used"].bit_count()
        if w["layer"] in HALF:
            d6 += 12*n
            size = 784384
        else:
            d4 += 12*n
            size = 686080
        prefix = sum(1 << w["next"][rank] for rank in prefix_ranks[w["layer"]]
                     if w["next"][rank] != EMPTY) if prefix_ranks else 0
        for mask, count in (("fill", "fills"), ("hit", "hits"), ("bypass", "bypass")):
            experts = w[mask].bit_count()
            expected[count] += 28*experts
            expected[mask + "_bytes"] += size*experts
            if mask != "bypass":
                suffixes = (w[mask] & prefix).bit_count()
                expected[count] -= 12*suffixes
                expected[mask + "_bytes"] -= (size-458752)*suffixes
                expected["bypass"] += 12*suffixes
                expected["bypass_bytes"] += (size-458752)*suffixes
        if prefix_ranks:
            w["prefix"] = prefix
    if (expected != counters or (d4, d6) != (p["projection"]["d4"], p["projection"]["d6"])
            or sum(expected[k] for k in FIELDS[:3]) != 28*p["mix"]["batches"]):
        raise ValueError("expert slots: slot traffic disagrees with EXP or projection work")
    p["resident_expert"] = dict(counters)
    for key in ("pin", "used", "hit", "fill"):
        p["resident_expert"][key] = [w[key] for w in waves]
    if prefix_ranks:
        p["resident_expert"]["prefix"] = [w["prefix"] for w in waves]
    p["sd_calls"] -= counters["hits"]
    p["sd_bytes"] -= counters["hit_bytes"]


def validate(lines, *, physical=True):
    return validate_slots(lines, physical=physical, fixed=False)


def validate_slots(lines, *, physical, fixed, quotas=QUOTAS, exchange=(), prompt=23,
                   prefix_ranks=(), tiles=(), decision_cap=None):
    # The placement decoder supplies independently checked rank counts.
    # Legacy TBLS and TBLF retain their original layout.
    if len(quotas) != LAYERS or any(q < 0 or q > EMPTY for q in quotas):
        raise ValueError("expert slots: invalid quota vector")
    if tiles != () and (not fixed or exchange or prompt != 33 or tiles not in ((1, 32), (16, 17), (32, 1))
                        or any(type(n) is not int for n in tiles)):
        raise ValueError("expert slots: unsupported fixed prefill tiles")
    width = max(4, max(quotas))
    tag, build = ("TBLF", "tblf28") if fixed else ("TBLS", "tbls28")
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith(("TBLS,", "TBLF,", "TBRQ,", "TBRX,", "TBRF,", "TBLJ,"))]
    if (not physical or not rows or not rows[0].startswith(f"{tag},MEDIA,build={build},")
            or any(not row.startswith(tag + ",") for row in rows)):
        raise ValueError(f"{tag} requires the physical slots guest")
    terminal = rows[-1]
    # Normalize the shared wire format only after checking every guest tag.
    if fixed:
        rows = ["TBLS," + row[5:] for row in rows]
    first = next((j for j, row in enumerate(rows) if row.startswith("TBLS,WAVE,")), -1)
    end = len(rows) - 3
    if (not 0 < first < end or not rows[first-1].startswith("TBLS,LAND,")
            or not rows[end].startswith("TBLS,IDS,")):
        raise ValueError("expert slots: requires WAVE rows between final LAND and IDS")
    phases, base = [], []
    for j, row in enumerate(rows[:first]):
        if row.startswith("TBLS,EXP,"):
            m = EXP.fullmatch(row)
            i = len(phases)
            if not m or int(m[1]) != i or not rows[j-1].startswith(f"TBLS,QKV,i={i},"):
                raise ValueError("expert slots: malformed or misplaced EXP")
            phases.append(dict(zip(FIELDS, map(int, m.groups()[1:]))))
        else:
            base.append("TBRQ," + row[5:])
    base.extend("TBRQ," + row[5:] for row in rows[end:])
    base[0] = base[0].replace(f"build={build},", "build=tbrq28,", 1)
    result = attention(base, prompt=prompt, tiles=tiles, extra_hits=sum(x["hits"] for x in phases),
                       decision_cap=decision_cap)
    expected = LAYERS*(len(phases)-1) + (LAYERS-1 if tiles else 0)
    if len(phases) != len(result["phases"]) or end-first != expected:
        raise ValueError("expert slots: incomplete EXP or WAVE rows")
    prefill = list(enumerate(tiles)) if tiles else [(None, prompt)]
    waves = []
    prior = [[EMPTY]*width for _ in range(LAYERS)]
    for i, (p, x) in enumerate(zip(result["phases"], phases)):
        current = []
        visits = ((), prefill, [(None, 1)])[min(i, 2)]
        for tile, positions in visits:
            for layer in range(LAYERS-1 if tile == 0 else LAYERS):
                w = decode_wave(rows[first + len(waves)], i, layer, prior[layer], fixed=fixed,
                                quotas=quotas, exchange=exchange, prompt=positions, tile=tile)
                if tile is not None:
                    w["tile"] = tile
                prior[layer] = w["next"]
                current.append(w)
                waves.append(w)
        _reconcile(p, x, current, prefix_ranks)
        if tiles:
            p["resident_expert"]["layers"] = [w["layer"] for w in current]
    result["waves"] = waves
    result["media"]["build"] = build
    result["terminal"] = terminal
    return result


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79

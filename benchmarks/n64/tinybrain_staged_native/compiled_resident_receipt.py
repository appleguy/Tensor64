"""Physical TBLJ capture decoder, layered over the independent TBLC decoder."""

from collections import Counter
import re

try:
    from tinybrain_live_resident_log import validate as live
except ModuleNotFoundError:
    from live_resident_receipt import validate as live

LAYERS, EXPERTS, BAND = 12, 24, 28672
FAN_DIGITS = "0123456789abcdefghijklmnopqrstuvw"
WAVE = re.compile(
    r"TBLJ,WAVE,i=(\d+),l=(\d+),old=(\d+),old_lba=(\d+),"
    r"e=(\d+),lba=(\d+),a=([123]),fan=([" + FAN_DIGITS + r"]{24})",
    re.ASCII,
)


# Capture-side seal of producer_manifest.inc for the pinned media. The
# deployed gate-r0 expert stride is checked against all 288 rows in the test.
GATE_BASE = (16194584, 16228876, 16263168, 16302068, 16336360, 16370652,
             16409552, 16443844, 16478136, 16517036, 16555936, 16594836)
GATE_LBA = tuple(tuple(base + 448*expert for expert in range(EXPERTS)) for base in GATE_BASE)


def decode_wave(line, *, phase, layer, prior, positions, lbas, prefer_carry=True):
    match = WAVE.fullmatch(line)
    if not match:
        raise ValueError("TBLJ malformed WAVE row")
    i, l, old, old_lba, expert, lba, action = map(int, match.groups()[:7])
    fan = [FAN_DIGITS.index(n) for n in match[8]]
    if ((i, l) != (phase, layer) or (old, old_lba) != prior
            or sum(fan) != 4 * positions or max(fan) > positions):
        raise ValueError("TBLJ invalid current demand or carry")
    if expert >= EXPERTS or lba != lbas[expert]:
        raise ValueError("TBLJ invalid gate-r0 identity")
    highest = max(fan)
    if prefer_carry and old < EXPERTS and fan[old] == highest:
        valid = expert == old
    else:
        valid = fan[expert] == highest and highest not in fan[:expert]
    expected_action = 1 if old == EXPERTS else 2 if (expert, lba) == prior else 3
    if not valid or action != expected_action:
        raise ValueError("TBLJ selection or action disagrees with demand and carry")
    return dict(phase=i, layer=l, prior_expert=old, prior_lba=old_lba, expert=expert,
                lba=lba, action={1: "fill", 2: "reuse", 3: "replace"}[action], fanout=fan)


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [line.strip() for line in lines if line.startswith(("TBLJ,", "TBLC,", "TBRQ,"))]
    if (not rows or not rows[0].startswith("TBLJ,MEDIA,build=tblj28,")
            or any(not row.startswith("TBLJ,") for row in rows)):
        raise ValueError("TBLJ requires its distinct physical guest")
    first = next((i for i, row in enumerate(rows) if row.startswith("TBLJ,WAVE,")), -1)
    last = len(rows) - 4
    if (first <= 0 or first >= last or not rows[first-1].startswith("TBLJ,LAND,")
            or not rows[last].startswith("TBLJ,LIVE,")):
        raise ValueError("TBLJ misplaced or missing WAVE rows")
    inherited = ["TBLC," + row[5:] for row in rows[:first] + rows[last:]]
    inherited[0] = inherited[0].replace("build=tblj28,", "build=tblc28,", 1)
    result = live(inherited, physical=physical)
    steps = result["ids"]["steps"]
    if not 0 <= steps <= 3 or last - first != LAYERS * (steps + 1):
        raise ValueError("TBLJ incomplete per-layer witness")
    prior = [(EXPERTS, 0)] * LAYERS
    actions = Counter()
    witnesses = []
    for phase in range(1, steps + 2):
        current = []
        for layer in range(LAYERS):
            w = decode_wave(rows[first+(phase-1)*LAYERS+layer], phase=phase,
                            layer=layer, prior=prior[layer], lbas=GATE_LBA[layer],
                            positions=23 if phase == 1 and layer < 11 else 1)
            prior[layer] = (w["expert"], w["lba"])
            actions[w["action"]] += 1
            current.append(w)
        p = result["phases"][phase]
        hits = sum(w["action"] == "reuse" for w in current)
        for key, scale in (("sd_calls", 1), ("sd_bytes", BAND)):
            bounds = p.pop(key + "_bounds", None)
            if bounds is not None:
                p[key] = bounds[1] - (hits - p["live_hit_bounds"][0]) * scale
                if not bounds[0] <= p[key] <= bounds[1]:
                    raise ValueError("TBLJ per-phase SD count outside aggregate bounds")
        p.pop("live_hit_bounds", None)
        p["live_hits"] = hits
        witnesses.extend(current)
    totals = result["live"]
    if (tuple(actions[a] for a in ("fill", "reuse", "replace"))
            != (totals["fills"]-totals["replaced"], totals["hits"], totals["replaced"])
            or sum(p["sd_calls"] for p in result["phases"]) != totals["sd_calls"]
            or sum(p["sd_bytes"] for p in result["phases"]) != totals["sd_bytes"]):
        raise ValueError("TBLJ witness disagrees with LIVE or SD totals")
    result["waves"] = witnesses
    result["media"]["build"] = "tblj28"
    result["terminal"] = rows[-1]
    return result

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79

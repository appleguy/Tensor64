"""Join post-handback counters with the live fill masks and selected program."""
import re

PHASE800_FIXTURE = "tinybrain-joint-whole-v6-phase800"
PHASE800_ROM = "208f18a6e8495f72a6c9594c28050d44b83d9818d8b197be3c849d37d58ac0ce"

Q6SCHED_FIXTURE = "tinybrain-joint-whole-v6-q6sched"
Q6SCHED_ROM = "4f9d10be36c4a930b83d917f55ec53b3b829efd560e843691f2223e3fe9a430a"

BOTH_ROM = "9c41b9073ac2ce82e16a4ee58ae33d5d88cd840b7b2227405688a360f73b695d"
SD_ROM = "d769498105fce7fb7e1ade12ddc72a62dda7afc75f694088b68d5d071238fc9a"
QI_ROM = "021d64243db437e1750df9f906bc6c27c8121139664a8372709038c094fc63ea"
LOOKAHEAD_ROM = "1453bdca92785bbeabbcf834b4bcd3659551737d769d2e21b7c7f66819be33cb"
OBSERVED_ROM = "b77c539bb27c010a0fdd49b6e049828844de568aae1376f609a27875e3389c7b"


ROLLING_EARLY = {OBSERVED_ROM: False, LOOKAHEAD_ROM: True, QI_ROM: True, SD_ROM: True, BOTH_ROM: True}


def _parse(line, kind, fields):
    names = fields.split()
    row = re.fullmatch("TBDS," + kind + "".join(f",{n}=([0-9]+)" for n in names), line)
    if row is None:
        raise ValueError(f"missing or malformed {kind}")
    return dict(zip(names, map(int, row.groups()), strict=True))


def _scheduled(chunks):
    calls = early = 0
    for chunk in chunks:
        if chunk["backend"] == "compound":
            continue
        if chunk["backend"] != "split":
            raise ValueError("unknown execution path")
        calls += chunk["count"]
        order = chunk["actions"]
        early += sum(a[1] == "SD_ISSUE" and i > 0 and order[i-1][1] == "PI_JOIN_RESTORE"
                     for i, a in enumerate(order))
    return calls, early


def reconcile(lines, split, *, events, decode):
    """decode verifies the exact image and original complete session independently."""
    return _join(lines, events, decode, _scheduled(split["chunks"]),
                 {g["layer"]: _scheduled(g["chunks"]) for g in split.get("experts", [])})


def _join(lines, events, decode, dense, experts):
    if isinstance(lines, str):
        lines = lines.splitlines()
    lines = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    if (len(lines) < 5 or not lines[1].startswith("TBDS,START,") or
            lines[2] != "TBDS,PLAN_ARM,grants=1"):
        raise ValueError("missing pre-acquisition marker")
    start = next((i for i, s in enumerate(lines) if s.startswith("TBDS,PLAN_DONE,")), -1)
    stop = next((i for i, s in enumerate(lines) if s.startswith("TBDS,DCACHE,")), -1)
    if (not 2 < start < stop or not lines[start-1].startswith("TBDS,SESSION,") or
            _parse(lines[start], "PLAN_DONE", "events")["events"] != events):
        raise ValueError("incomplete lifecycle or misplaced counters")
    result = decode(lines[:2] + lines[3:start] + lines[stop:])
    phases = result["phases"]
    if stop-start-1 != 3*len(phases):
        raise ValueError("incomplete transfer counters")
    for i, p in enumerate(phases):
        j = start + 1 + i*3
        g = _parse(lines[j], "GRANTS", "i native native_bytes compound compound_bytes")
        if (g["i"], g["native"], g["native_bytes"]) != (
                i, p["copies"], p["pi_bytes"]-p["direct_bytes"]):
            raise ValueError("native issue mismatch")
        calls, size = g["native"]+g["compound"], g["native_bytes"]+g["compound_bytes"]
        exp = p.get("resident_expert", {})
        mask = exp.get("fill", ())
        issued = {}
        for k, name in enumerate(("dense", "expert")):
            r = _parse(lines[j+k+1], "ISSUE",
                       "i expert sd early bytes ready pi joined used released kept")
            if r["i"] != i or r["expert"] != k or any(
                    r[field] != r["sd"] for field in ("ready","pi","joined","used","released","kept")):
                raise ValueError("unjoined or misattributed transfer")
            if k:
                expected = tuple(sum(m.bit_count() * experts.get(layer, (0,0))[n]
                                     for layer, m in enumerate(mask)) for n in range(2))
                available = exp.get("fills", 0), exp.get("fill_bytes", 0)
            else:
                available = tuple(sum(p[group][field] for group in ("resident", "resident_attention"))
                                  for field in ("fills", "fill_bytes"))
                expected = dense if available[0] else (0, 0)
            if ((r["sd"],r["early"]) != expected or r["sd"] > available[0] or
                    r["bytes"] > available[1] or r["bytes"] % 512 or
                    r["bytes"] < r["sd"]*512 or (not r["sd"] and r["bytes"]) or
                    (r["sd"] == available[0] and r["bytes"] != available[1])):
                raise ValueError(f"{name} issue count or transferred bytes differ from plan")
            calls += r["sd"]
            size += r["bytes"]
            issued[name] = r
        if (calls, size) != (p["singleton"]["calls"], p["singleton"]["bytes"]):
            raise ValueError("unassigned singleton traffic")
        p["issued"] = dict(grants=g, **issued)
    result["lifecycle_events"] = events
    return result


BANK_ROMS = {
    "tinybrain-joint-whole-v6-bank2": "8b5fe5de6f1dfa39b0761e4d6e64492a6e5a4a0543c436f61795439a7970475e",
    "tinybrain-joint-whole-v6-bank3": "a616d5e8caa8aabd4efb69bd4b2ce3440d3ce8254629a163364178519e4bf048",
}


def validate(lines, *, physical=True, rom_zhash, fixture=None):
    """Streamed scorer for the measured build. No plan files required on the host."""
    if fixture in BANK_ROMS:
        if rom_zhash != BANK_ROMS[fixture]:
            raise ValueError("bank fixture and linked ROM disagree")
        early_pi, offset = True, 0
    elif fixture == Q6SCHED_FIXTURE or rom_zhash == Q6SCHED_ROM:
        if fixture != Q6SCHED_FIXTURE or rom_zhash != Q6SCHED_ROM:
            raise ValueError("scheduled Q6 fixture and linked ROM disagree")
        early_pi, offset = True, 0x700
    elif fixture == PHASE800_FIXTURE or rom_zhash == PHASE800_ROM:
        if fixture != PHASE800_FIXTURE or rom_zhash != PHASE800_ROM:
            raise ValueError("phase800 fixture and linked ROM disagree")
        early_pi, offset = True, 0x800
    elif rom_zhash in ROLLING_EARLY:
        early_pi, offset = ROLLING_EARLY[rom_zhash], 0x700
    else:
        raise ValueError("TBDS observation requires the observed ROM")
    try:
        from tinybrain_joint_whole_v6_log import _split
    except ModuleNotFoundError:
        from pathlib import Path
        from runpy import run_path
        _split = run_path(str(Path(__file__).with_name("joint_whole_v6_receipt.py")))["_split"]
    # These counts apply to this link only. Tests derive them from the selected
    # schedule and verify the streaming decoder against generic reconcile().
    return _join(lines, 17, lambda rows: _split(
        rows, physical, rom_zhash, early_pi=early_pi, offset=offset),
                 (692, 581), dict.fromkeys(range(12), (28, 24)))


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1

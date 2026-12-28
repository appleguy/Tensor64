"""Validate the V6LO logical-plane and V6RT rank-transition PI receipts."""
from collections import deque

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from sc64_trace import MASK, fields, uint


END = "V6LO,END,mode=image_c,cases=32,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
PLAN = dict(rows=768, ranks=4, tiles=16, req=48, packet=26880, depth=3320, down=420,
            identity=228, lookup=99, arms="ollolool", modes="sc/sw/ac/aw")
RT_END = "V6RT,END,mode=image_c,cases=12,errors=0,restored=1"
RT_FALLBACK = RT_END.replace("image_c", "fallback")
RT_PLAN = dict(arms="cxddxccxddxc", keys="4/18/17/11", depths="4/4/3/4", rows=768,
               down=512, gate=768, bands=12)
LAYOUT = dict(lease=0x00195ac0, limit=0x00695ac0, vi=0x00181a80, parity0=0x00600040,
              parity1=0x00610040, planes=0x00030780)
KEYS = (4, 18, 17, 11)
GATES = (0x100c8000, 0x100e8000, 0x100b1a00, 0x100a0000)
DOWNS = (0x100c1e00, 0x100e1e00, 0x10101e00, 0x10121e00)
STRINGS = {"mode", "modes", "build", "arms", "arm", "keys", "depths", "pi", "cache", "kind"}


def read(rows, prefix, tag, names):
    parts = rows.popleft().split(",") if rows else []
    values = fields(parts[2:])
    if parts[:2] != [prefix, tag] or list(values) != names.split():
        raise ValueError(f"missing or malformed {prefix} {tag}")
    return {k: v if k in STRINGS else uint(v, 32) for k, v in values.items()}


def ordered(origin, *points):
    times = [(t-origin) & MASK for t in points]
    return all(a < b for a, b in zip(times, times[1:]))


def logical_sample(rows, i, arm, window):
    c = read(rows, "V6LO", "CASE", "id arm pi cache depth order total")
    s = read(rows, "V6LO", "STAMP", "id start lookup_end exec_end upkeep_end combine_end end")
    p = read(rows, "V6LO", "PART", "id dispatch issue join wire_busy req bytes")
    check = read(rows, "V6LO", "CHECK", "id raw_bad plane_bad out_bad guard_bad pi_bad ok")
    group = PLAN["modes"].split("/")[i//len(PLAN["arms"])]
    if ((c["id"], s["id"], p["id"], c["arm"], c["pi"], c["cache"], c["depth"], c["order"])
            != (i, i, i, arm, *group, PLAN["depth"], PLAN["identity" if arm == "o" else "lookup"])
            or check != dict(id=i, raw_bad=0, plane_bad=0, out_bad=0, guard_bad=0, pi_bad=0, ok=1)):
        raise ValueError(f"wrong V6LO arm, order or checks at {i}")
    times = [s[k] for k in ("start", "lookup_end", "exec_end", "upkeep_end", "combine_end", "end")]
    lookup, execute, upkeep, combine, tail = [(b-a) & MASK for a, b in zip(times, times[1:])]
    total = (s["end"]-s["start"]) & MASK
    other = execute-p["dispatch"]-p["issue"]-p["join"]
    if (not ordered(s["start"], *times) or not 0 < total == c["total"] < window < 2**31
            or (p["req"], p["bytes"]) != (48, 48*26880) or p["wire_busy"] > p["req"]
            or min(other, p["dispatch"], p["issue"], p["join"]) <= 0):
        raise ValueError(f"wrong V6LO stamps or execution parts at {i}")
    # Dispatch, issue and joins are disjoint within exec. The residual
    # includes loop and host work as well as the sweeps.
    return dict(c, stamp=s, part=p, check=check, lookup=lookup, exec=execute,
                dispatch=p["dispatch"], issue=p["issue"], join=p["join"], wire_busy=p["wire_busy"],
                exec_other=other, upkeep=upkeep, combine=combine, end_tail=tail,
                excluding_join=total-p["join"], excluding_pi=total-p["issue"]-p["join"])


def transfer(rows, i, service, logical, gate):
    p = read(rows, "V6RT", "PI", "id service kind key cart dram bytes issue len_lo len_hi "
             "join_lo join_hi first final polls")
    if gate:
        expected = ("g", KEYS[logical], GATES[logical], LAYOUT["parity0"], 28416)
    else:
        expected = ("d", KEYS[logical], DOWNS[logical], LAYOUT["parity1"], 18944)
    if ((p["id"], p["service"], p["kind"], p["key"], p["cart"], p["dram"], p["bytes"])
            != (i, service, *expected) or p["first"] & 4 or p["final"] & 7 or not p["polls"]
            or bool(p["first"] & 3) != (p["polls"] > 1)
            or p["polls"] == 1 and p["first"] != p["final"]):
        raise ValueError(f"wrong V6RT PI request or status at {i}/{service}")
    # join_hi follows the clear observation but precedes interrupt clearing
    # and cache invalidation. Issue-to-idle includes any intervening work.
    join = (p["join_hi"]-p["join_lo"]) & MASK
    return dict(p, to_len=(p["len_lo"]-p["issue"]) & MASK,
                launch=(p["len_hi"]-p["issue"]) & MASK, join=join, visible_wait=join,
                issue_to_idle=(p["join_hi"]-p["issue"]) & MASK)


def rank_sample(rows, i, arm, window):
    c = read(rows, "V6RT", "CASE", "id arm first order")
    s = read(rows, "V6RT", "STAMP", "id start select_end combine_start end")
    order = 180 if arm == "d" else 228
    if ((c["id"], s["id"], c["arm"], c["first"], c["order"]) != (i, i, arm, int(i == 0), order)
            or not ordered(s["start"], s["start"], s["select_end"], s["combine_start"], s["end"])):
        raise ValueError(f"wrong V6RT case, rank permutation or stamps at {i}")
    total = (s["end"]-s["start"]) & MASK
    if not 0 < total < window < 2**31:
        raise ValueError(f"wrong V6RT window at {i}")
    ranks = []
    for service in range(4):
        logical = (order >> (2*service)) & 3
        r = read(rows, "V6RT", "RANK", "id service logical key bind gate_start gate_end down_start "
                 "stage_start terminal_start terminal_end end")
        if (r["id"], r["service"], r["logical"], r["key"]) != (i, service, logical, KEYS[logical]):
            raise ValueError(f"wrong V6RT logical plane at {i}/{service}")
        gate = transfer(rows, i, service, logical, True)
        down = transfer(rows, i, service, logical, False)
        ranks.append(dict(r, gate_pi=gate, down_pi=down))

    # The guest prints the gate PI under its consumer. Only the first
    # consumer issues its own gate. Every later gate spans the preceding
    # terminal band and joins before that preceding service returns.
    chronology = [s["select_end"]]
    for service, r in enumerate(ranks):
        chronology.append(r["bind"])
        if service == 0:
            g = r["gate_pi"]
            chronology.extend((g["issue"], g["len_lo"], g["len_hi"], g["join_lo"], g["join_hi"]))
        d = r["down_pi"]
        chronology.extend((r["gate_start"], r["gate_end"], r["down_start"], r["stage_start"],
                           d["issue"], d["len_lo"], d["len_hi"], d["join_lo"], d["join_hi"]))
        if service < 3:
            g = ranks[service+1]["gate_pi"]
            chronology.extend((g["issue"], g["len_lo"], g["len_hi"], r["terminal_start"],
                               r["terminal_end"], g["join_lo"], g["join_hi"]))
        else:
            chronology.extend((r["terminal_start"], r["terminal_end"]))
        chronology.append(r["end"])
    if not ordered(s["start"], *chronology, s["combine_start"]):
        raise ValueError(f"wrong V6RT issue, carry or join order at {i}")
    check = read(rows, "V6RT", "CHECK", "id raw_bad plane_bad gate_bad mix_bad pi_bad guard_bad ok")
    if check != dict(id=i, raw_bad=0, plane_bad=0, gate_bad=0, mix_bad=0, pi_bad=0, guard_bad=0, ok=1):
        raise ValueError(f"failed V6RT exactness check at {i}")
    return dict(c, stamp=s, check=check, ranks=ranks, total=total, select=(s["select_end"]-s["start"]) & MASK,
                combine=(s["end"]-s["combine_start"]) & MASK)


def verify(lines, *, transition=False):
    rows = deque(lines)
    if transition:
        prefix, build, plan, sample = "V6RT", "v6rt28", RT_PLAN, rank_sample
        success, fallback = RT_END, RT_FALLBACK
        sequence = plan["arms"]
    else:
        prefix, build, plan, sample = "V6LO", "v6logical1", PLAN, logical_sample
        success, fallback = END, FALLBACK
        sequence = plan["arms"] * len(plan["modes"].split("/"))
    image, mode, supported = image_profile(rows, prefix)
    boot = read(rows, prefix, "BOOT", "build memory schema cases")
    if (boot != dict(build=build, memory=8388608, schema=1, cases=len(sequence))
            or read(rows, prefix, "PLAN", " ".join(plan)) != plan):
        raise ValueError(f"wrong {prefix} build or plan")
    if transition:
        layout = read(rows, prefix, "LAYOUT", " ".join(LAYOUT))
        if layout != LAYOUT:
            raise ValueError("wrong V6RT placements")
        extra = dict(layout=layout)
    else:
        transport = read(rows, prefix, "TRANSPORT", "req bytes bad ok")
        if transport != dict(req=4, bytes=107520, bad=0, ok=1):
            raise ValueError("failed V6LO preliminary transfers")
        extra = dict(transport=transport)
    profiles, cases = [], []
    for i, arm in enumerate(sequence):
        p = read(rows, prefix, "PROFILE", "id mode boot data restored fast_on fast_end fast_off window ok")
        check_profile(dict(p, **{"pass": p["id"]}), image, i)
        case = sample(rows, i, arm, p["window"])
        if cases and not 0 < (case["stamp"]["start"]-cases[-1]["stamp"]["end"]) & MASK < 2**31:
            raise ValueError(f"overlapping {prefix} cases at {i}")
        profiles.append(p)
        cases.append(case)
    terminal = success if supported else fallback
    if list(rows) != [terminal]:
        raise ValueError(f"incomplete or extra {prefix} records")
    return dict(image=image, mode=mode, boot=boot, plan=plan, profiles=profiles, cases=cases,
                terminal=terminal, timing_usable=supported, units="Count", **extra)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.154

"""Verify V6HS signed readout streams and isolated 72-row tail controls."""
from collections import deque

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from sc64_trace import fields, uint
from v6_head_stream_log import ARMS, ROW, TILE, layout


END = "V6HS,END,mode=image_c,cases=10,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
PLAN = dict(impl="dppdpddpdd", arms="bbbbbbbbtt", rows=104, bands=16, bytes=1048320)
ORACLES = {"b": (827, 0x4297b2f6), "t": (31934, 0x42317f46)}
STRINGS = {"mode", "build", "scope", "impl", "arms", "arm"}
POINTS = ("issue_start", "len_end", "issue_end", "join_start", "join_end", "work_start",
          "prime_end", "tail_start", "sp_end", "work_end", "select_end")


def read(rows, tag, keys):
    parts = rows.popleft().split(",") if rows else []
    data = fields(parts[2:])
    if parts[:2] != ["V6HS", tag] or list(data) != keys.split():
        raise ValueError(f"missing or malformed V6HS {tag}")
    return {k: v if k in STRINGS else uint(v, 32) for k, v in data.items()}


def profile(rows, image, scope, i):
    p = read(rows, "PROFILE", "scope id mode boot data restored fast_on fast_end fast_off window ok")
    if p["scope"] != scope or not 0 < p["window"] < 2**31:
        raise ValueError(f"wrong V6HS {scope} window at {i}")
    check_profile(dict(p, **{"pass": p["id"]}), image, i)
    return p


def packet(arm, b):
    # Same two PI landing slots and page padding as V6H branch B and tail.
    slot = layout(arm, b)
    return dict(b=b, src=slot["src"], dst=slot["dst"], bytes=slot["bytes"], wr_len=slot["bytes"]-1)


def sample(rows, case, b):
    r = read(rows, "BAND", "id b src dst bytes wr_len " + " ".join(POINTS) + " issue_status join_status")
    i = case["id"]
    if (not dict(packet(case["arm"], b), id=i).items() <= r.items()
            or r["issue_status"] & 7 or r["join_status"] & 4):
        raise ValueError(f"wrong V6HS packet at {i}/{b}")
    t = {k: (r[k]-case["start"]) % 2**32 for k in POINTS}
    seq = [t[k] for k in POINTS]
    if (seq[0] < case["prep"] or seq[-1] > case["total"]
            or any(x >= y for x, y in zip(seq, seq[1:]))):
        raise ValueError(f"wrong V6HS band order at {i}/{b}")
    # In the guest work_end is select_start. CASE.work ends at sp_end,
    # leaving the return to the caller in the unassigned elapsed time.
    r.update(pi_open=t["issue_end"]-t["issue_start"], pi_join=t["join_end"]-t["join_start"],
             work=t["sp_end"]-t["work_start"], prime=t["prime_end"]-t["work_start"],
             dispatch=t["work_end"]-t["sp_end"], body=t["tail_start"]-t["prime_end"],
             drain=t["sp_end"]-t["tail_start"], select=t["select_end"]-t["work_end"])
    return r, t


def stream(rows, i, arm, impl):
    c = read(rows, "CASE", "id arm impl rows bands bytes cmds setup imem prep pi_open pi_join "
             "work prime drain select total start end")
    count, width = ARMS[arm]
    expected = dict(id=i, arm=arm, impl=impl, rows=count*width, bands=count,
                    bytes=count*width*ROW, cmds=count)
    if (not expected.items() <= c.items() or not 0 < c["imem"] < c["setup"] < 2**31
            or not 0 < c["total"] < 2**31 or (c["end"]-c["start"]) % 2**32 != c["total"]):
        raise ValueError(f"wrong V6HS case, layout or raw endpoint at {i}")
    c["body"] = c["work"]-c["prime"]-c["drain"]
    c["residual"] = c["total"]-sum(c[k] for k in ("prep", "pi_open", "pi_join", "work", "select"))
    # Only three of sixteen bands have raw endpoints. The tail has one of one.
    bands = (0, 1, count-1) if count > 1 else (0,)
    samples, times = zip(*(sample(rows, c, b) for b in bands))
    if count > 1:
        first, second, last = times
        if not (first["join_end"] < second["issue_start"] < second["issue_end"] < first["work_start"]
                and first["select_end"] < second["join_start"]
                and second["select_end"] < last["issue_start"]):
            raise ValueError(f"wrong V6HS PI lookahead at {i}")
    if not c["prep"] or sum(s["dispatch"] for s in samples) > c["residual"]:
        raise ValueError(f"wrong V6HS preparation or stage accounting at {i}")
    for key in ("pi_open", "pi_join", "prime", "body", "drain", "select"):
        remaining = c[key]-sum(s[key] for s in samples)
        if (count == 1 and remaining != 0) or (count > 1 and remaining < count-len(samples)):
            raise ValueError(f"inconsistent V6HS {key} at {i}")
    check = read(rows, "CHECK", "id raw_bad logit_bad guard_bad dmem_bad len_bad argmax logit_bits ok")
    argmax, bits = ORACLES[arm]
    if check != dict(id=i, raw_bad=0, logit_bad=0, guard_bad=0, dmem_bad=0, len_bad=0,
                     argmax=argmax, logit_bits=bits, ok=1):
        raise ValueError(f"wrong V6HS oracle, guard or PI length at {i}")
    return dict(c, samples=list(samples), check=check)


def verify(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "V6HS")
    boot = read(rows, "BOOT", "build memory schema cases")
    if boot != dict(build="v6hss28", memory=8388608, schema=1, cases=10):
        raise ValueError("wrong V6HS build or case count")
    plan = read(rows, "PLAN", "impl arms rows bands bytes")
    init = read(rows, "INIT", "claim")
    if plan != PLAN or not 0 < init["claim"] < 2**31:
        raise ValueError("wrong V6HS plan or slot claim")
    profiles, cases = [], []
    for i, (arm, impl) in enumerate(zip(plan["arms"], plan["impl"])):
        p = profile(rows, image, "case", i)
        c = stream(rows, i, arm, impl)
        if c["total"] >= p["window"]:
            raise ValueError(f"V6HS profile does not enclose stream at {i}")
        profiles.append(p)
        cases.append(c)
    transport_profiles, transport = [], []
    for i in range(plan["bands"]+1):
        arm, b = ("b", i) if i < plan["bands"] else ("t", 0)
        transport_profiles.append(profile(rows, image, "transport", i))
        r = read(rows, "TRANSPORT", "id arm b src dst bytes wr_len alias_changed bad")
        expected = dict(packet(arm, b), id=i, arm=arm, bad=0)
        # The scale alias probe counts 16-bit values, eight per tile.
        if not expected.items() <= r.items() or not 0 < r["alias_changed"] <= 8*(r["bytes"]//TILE):
            raise ValueError(f"wrong V6HS transport or alias test at {i}")
        transport.append(r)
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra V6HS results")
    return dict(boot=boot, mode=mode, image=image, plan=plan, init=init, cases=cases, profiles=profiles,
                transport_profiles=transport_profiles, transport=transport, terminal=terminal,
                timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.101

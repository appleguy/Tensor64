"""Replay V6E, V6L and V6J router records and matched V6HL PI landings."""
from collections import deque

from sc64_trace import fields, uint


END = "V6E,END,cases=24,errors=0"
BOOT = dict(build="v6early28", memory=8388608, schema=1, cases=24)
PLAN = dict(arms="soosossopppp", rows=24, cols=768, be_bytes=76800, early_k=8, post_k=4)
LAYOUT_END = "V6L,END,cases=48,errors=0"
LAYOUT_BOOT = dict(build="v6layout28", memory=8388608, schema=1, cases=48)
LAYOUT_PLAN = dict(arms="arebsppsberaarebsppsbera", rows=24, cols=768, weight_bytes=76800,
                   early_k=8, post_k=4)
RANKS = {"regular": (16, 17, 11, 10, 6, 7, 15, 18), "ties": tuple(range(8))}
HINT_END = "V6J,END,cases=12,errors=0"
HINT_PLAN = dict(rows=24, cols=768, k=8, wbytes=18432, scale_bytes=96, act_bytes=1536,
                 strips=3, tiles=3, code_bytes=352)
HINT_RANKS = dict(regular="0/15/8/3/1/23/21/17", edge="0/1/2/3/4/5/6/7", zero="0/1/2/3/4/5/6/7")
LANDING_END = "V6HL,END,mode=image_c,cases=18,errors=0,restored=1"
LANDING_FALLBACK = LANDING_END.replace("image_c", "fallback")
LANDING_PLAN = dict(shape="v/u/q", arms="isoosi", rows=24, cols=768, k=8, code_bytes=352)
LANDINGS = (dict(shape="v", bytes=52224, cart=0x10081000, dram=0x00641f00),
            dict(shape="u", bytes=25600, cart=0x10087800, dram=0x00648700),
            dict(shape="q", bytes=28416, cart=0x100a1000, dram=0x00641f00))
HINT_STAGES = ("act", "setup", "work", "drain", "rank_count")


def read(rows, prefix, tag, keys):
    parts = rows.popleft().split(",") if rows else []
    values = fields(parts[2:])
    if parts[:2] != [prefix, tag] or list(values) != keys.split():
        raise ValueError(f"missing or invalid {prefix} {tag}")
    return {k: v if k in ("build", "fixture", "arms", "arm", "rank", "shape", "mode") else uint(v, 32)
            for k, v in values.items()}


def sample(rows, prefix, i, fixture, arm, previous, k, post):
    case = read(rows, prefix, "CASE", "id fixture arm k cold norm scores select prob wall")
    if (case["id"], case["fixture"], case["arm"], case["k"], case["cold"]) != (i, fixture, arm, k, 1):
        raise ValueError(f"wrong {prefix} fixture, arm, k or cache condition at {i}")
    stamp = read(rows, prefix, "STAMP", "id start norm_end scores_end select_end end")
    # Rebase the raw Count values once. Only the post-router arm takes
    # a fifth timestamp. The other arms return select_end as end.
    norm, scores, select, wall = ((stamp[key] - stamp["start"]) % 2**32
                                  for key in ("norm_end", "scores_end", "select_end", "end"))
    if (stamp["id"] != i or not 0 < norm < scores < select <= wall < 2**31
            or (wall > select) != post
            or previous is not None and not 0 < (stamp["start"] - previous) % 2**32 < 2**31):
        raise ValueError(f"wrong {prefix} endpoint order at {i}")
    if (case["norm"], case["scores"], case["select"], case["prob"], case["wall"]) != (
            norm, scores-norm, select-scores, wall-select, wall):
        raise ValueError(f"{prefix} stages disagree with raw Count at {i}")
    check = read(rows, prefix, "CHECK", "id rank norm_bad score_bad rank_bad prob_bad ok")
    ranks = "/".join(map(str, RANKS[fixture][:k]))
    if check != dict(id=i, rank=ranks, norm_bad=0, score_bad=0, rank_bad=0, prob_bad=0, ok=1):
        raise ValueError(f"{prefix} normalization, score, order or probability failure at {i}")
    return dict(case, stamp=stamp, check=check)


def verify(lines, *, layout=False):
    # The letter s is an early score in V6E and a post-router score in V6L.
    prefix, expected_boot, expected_plan, post_arms, terminal = (
        ("V6L", LAYOUT_BOOT, LAYOUT_PLAN, "bsp", LAYOUT_END) if layout else
        ("V6E", BOOT, PLAN, "p", END))
    rows = deque(lines)
    boot = read(rows, prefix, "BOOT", "build memory schema cases")
    plan = read(rows, prefix, "PLAN", " ".join(expected_plan))
    cal = read(rows, prefix, "CAL", "min max")
    if boot != expected_boot or plan != expected_plan or not 0 < cal["min"] <= cal["max"] < 2**31:
        raise ValueError(f"wrong {prefix} boot, plan or calibration")
    cases = []
    for fixture in RANKS:
        for arm in plan["arms"]:
            previous = cases[-1]["stamp"]["end"] if cases else None
            post = arm in post_arms
            k = plan["post_k" if post else "early_k"]
            cases.append(sample(rows, prefix, len(cases), fixture, arm, previous, k, post))
    if list(rows) != [terminal]:
        raise ValueError(f"incomplete or extra {prefix} records")
    return dict(boot=boot, plan=plan, cal=cal, cases=cases, terminal=terminal,
                timing_usable=False, units="Count")


def hint_counts(s, start, end):
    """Measure the five cold W8 hint stages without adding PI issue or join."""
    keys = (start, "act_end", "setup_end", "work_end", "drain_end", end)
    ticks = [(s[key]-s[start]) % 2**32 for key in keys]
    spans = [b-a for a, b in zip(ticks, ticks[1:])]
    if min(spans) <= 0 or ticks[-1] >= 2**31:
        raise ValueError(f"wrong hint stage order at {s['id']}")
    return dict(zip(HINT_STAGES, spans))


def verify_hint(lines):
    """Signed W8/A12 hint. All five stages are charged on each cold case."""
    rows = deque(lines)
    boot = read(rows, "V6J", "BOOT", "build memory schema cases")
    plan = read(rows, "V6J", "PLAN", " ".join(HINT_PLAN))
    cal = read(rows, "V6J", "CAL", "min max")
    if (boot != dict(build="v6hint28", memory=8388608, schema=1, cases=12)
            or plan != HINT_PLAN or not 0 < cal["min"] <= cal["max"] < 2**31):
        raise ValueError("wrong V6J boot, plan or calibration")
    cases = []
    for fixture, ranks in HINT_RANKS.items():
        for _ in range(4):
            i = len(cases)
            case = read(rows, "V6J", "CASE", "id fixture cold act setup work drain rank_count wall")
            if (case["id"], case["fixture"], case["cold"]) != (i, fixture, 1):
                raise ValueError(f"wrong V6J fixture, case or cache condition at {i}")
            stamp = read(rows, "V6J", "STAMP", "id start act_end setup_end work_end drain_end end")
            spans = hint_counts(stamp, "start", "end")
            if stamp["id"] != i or cases and not 0 < (stamp["start"]-cases[-1]["stamp"]["end"]) % 2**32 < 2**31:
                raise ValueError(f"wrong V6J endpoint order at {i}")
            if case["wall"] != sum(spans.values()) or not spans.items() <= case.items():
                raise ValueError(f"V6J stages disagree with raw Count at {i}")
            check = read(rows, "V6J", "CHECK", "id rank act_bad partial_bad dot_bad score_bad rank_bad guard_bad ok")
            if check != dict(id=i, rank=ranks, act_bad=0, partial_bad=0, dot_bad=0, score_bad=0,
                             rank_bad=0, guard_bad=0, ok=1):
                raise ValueError(f"V6J arithmetic, ranking or guard failure at {i}")
            cases.append(dict(case, stamp=stamp, check=check))
    if list(rows) != [HINT_END]:
        raise ValueError("incomplete or extra V6J records")
    return dict(boot=boot, plan=plan, cal=cal, cases=cases, terminal=HINT_END,
                timing_usable=False, units="Count")


def landing_counts(case, s, p, window):
    """Partition wall time while keeping PI completion as a sampled interval."""
    i, arm = case["id"], case["arm"]
    serial, active = arm == "s", arm != "i"

    def at(key):
        return (key-s["start"]) % 2**32

    begin, rank, wall = (at(s[k]) for k in ("hint_start", "rank_end", "end"))
    lo, hi = at(p["join_lo"]), at(p["join_hi"])
    issue = at(s["len_hi"]) if active else 0
    if active:
        if not 0 < at(s["len_lo"]) < issue:
            raise ValueError(f"wrong V6HL PI issue stamps at {i}")
    elif s["len_lo"] or s["len_hi"]:
        raise ValueError(f"unexpected V6HL idle issue at {i}")
    order = (lo, hi, begin, rank) if serial else (begin, rank, lo, hi)
    if (s["id"] != i or p["id"] != i or case["wall"] != wall or not wall < window < 2**31
            or any(a >= b for a, b in zip((issue, *order), (*order, wall)))):
        raise ValueError(f"wrong V6HL wall, join or hint order at {i}")
    first, polls = p["first"], p["polls"]
    busy = bool(first & 3)
    if p["final"] & 7 or first & 4 or p["idle_hi"] != p["join_hi"]:
        raise ValueError(f"wrong V6HL PI status or idle stamp at {i}")
    if busy:
        # busy_lo precedes the last busy sample. Two polls put this at
        # join_lo, even if the live Count happened to wrap to zero.
        last = at(p["busy_lo"])
        if (not active or not 2 <= polls <= hi-lo or not lo <= last < hi
                or (polls == 2) != (last == lo)):
            raise ValueError(f"wrong V6HL busy interval at {i}")
    elif polls != 1 or p["busy_lo"] or p["final"] != first:
        raise ValueError(f"wrong V6HL first-clear join at {i}")

    stages = hint_counts(s, "hint_start", "rank_end")
    # The PI interrupt clear always follows the later of ranking and
    # joining. A one-poll join gives no earlier PI completion stamp.
    return dict(stages, hint=rank-begin, issue=issue, pre_hint=begin-(hi if serial else issue),
                pre_join=lo-(issue if serial else rank), join=hi-lo, clear=wall-max(rank, hi),
                join_busy=busy, len_store=issue-at(s["len_lo"]) if active else 0,
                busy_span=last-lo if busy else 0,
                pi_lower=max(0, last-issue) if busy else 0,
                pi_upper=hi-at(s["len_lo"]) if active else 0)


def landing_sample(rows, i, landing, arm, window, previous):
    c = read(rows, "V6HL", "CASE", "id shape arm first bytes wall")
    size = 0 if arm == "i" else landing["bytes"]
    if (c["id"], c["shape"], c["arm"], c["first"], c["bytes"]) != (
            i, landing["shape"], arm, int(i == 0), size):
        raise ValueError(f"wrong V6HL landing, order or length at {i}")
    s = read(rows, "V6HL", "STAMP", "id start len_lo len_hi hint_start act_end setup_end work_end drain_end rank_end end")
    p = read(rows, "V6HL", "PI", "id join_lo join_hi first final polls busy_lo idle_hi")
    if previous is not None and not 0 < (s["start"]-previous) % 2**32 < 2**31:
        raise ValueError(f"overlapping V6HL cases at {i}")
    counts = landing_counts(c, s, p, window)
    check = read(rows, "V6HL", "CHECK", "id rank act_bad partial_bad dot_bad score_bad rank_bad guard_bad pi_bad pi_guard ok")
    if check != dict(id=i, rank=HINT_RANKS["regular"], act_bad=0, partial_bad=0, dot_bad=0,
                     score_bad=0, rank_bad=0, guard_bad=0, pi_bad=0, pi_guard=0, ok=1):
        raise ValueError(f"V6HL W8 arithmetic, landing or guard failure at {i}")
    return dict(c, stamp=s, pi=p, check=check, **counts)


def verify_landing(lines):
    from q8_pipe_log import check_profile
    from sc64_crossing_log import image_profile

    rows = deque(lines)
    image, mode, supported = image_profile(rows, "V6HL")
    boot = read(rows, "V6HL", "BOOT", "build memory schema cases")
    plan = read(rows, "V6HL", "PLAN", " ".join(LANDING_PLAN))
    landings = [read(rows, "V6HL", "LAND", "shape bytes cart dram") for _ in LANDINGS]
    if (boot != dict(build="v6hl28", memory=8388608, schema=1, cases=18)
            or plan != LANDING_PLAN or tuple(landings) != LANDINGS):
        raise ValueError("wrong V6HL build, plan or landing geometry")
    profiles, cases = [], []
    for landing in landings:
        for arm in plan["arms"]:
            i = len(cases)
            p = read(rows, "V6HL", "PROFILE", "id mode boot data restored fast_on fast_end fast_off window ok")
            check_profile(dict(p, **{"pass": p["id"]}), image, i)
            previous = cases[-1]["stamp"]["end"] if cases else None
            cases.append(landing_sample(rows, i, landing, arm, p["window"], previous))
            profiles.append(p)
    terminal = LANDING_END if supported else LANDING_FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra V6HL results")
    return dict(image=image, mode=mode, boot=boot, plan=plan, landings=landings,
                profiles=profiles, cases=cases, terminal=terminal, timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.66, .70, .73, .139

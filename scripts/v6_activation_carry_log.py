"""Check V6AD matched down-activation preparation before or during PI."""
from collections import deque

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from v6_consumer_pi_log import SHAPES
from v6_value_rsp_log import read


END = "V6AD,END,mode=image_c,cases=16,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
PLAN = dict(order="saassaas", shapes="46", pairs=4, warm_pairs=1)
SOURCES = {4: 0x100c1000, 6: 0x10081000}
POINTS = "start issue_start len_end prep_start prep_end join_start idle_end end"


def timing(c, window):
    """Convert unsigned Count to offsets while preserving all guest stamps."""
    t = {key: (c[key]-c["start"]) % 2**32 for key in POINTS.split()}
    active = c["arm"] == "a"
    pi = [t["issue_start"], t["len_end"]]
    prep = [t["prep_start"], t["prep_end"]]
    order = [0] + (pi+prep if active else prep+pi) + [t["join_start"], t["idle_end"], t["end"], window]
    if window >= 2**31 or any(x >= y for x, y in zip(order, order[1:])):
        raise ValueError(f"wrong V6AD Count order or profile at {c['id']}")
    # to_len and lead share the PI issue origin. Only the active arm
    # can carry preparation. Wait includes the first idle observation.
    # Clear includes PI interrupt acknowledgement and the function return.
    # The guest checker calls just that post-idle cost ActivationCarry.join.
    c.update(offsets=t, wall=t["end"], to_len=t["len_end"]-t["issue_start"],
             lead=t["prep_start"]-t["issue_start"] if active else None,
             len_to_prep=t["prep_start"]-t["len_end"] if active else None,
             prep_to_join=t["join_start"]-t["prep_end"],
             pre_poll=t["join_start"]-max(t["prep_end"], t["len_end"]),
             len_to_idle_hi=t["idle_end"]-t["len_end"],
             prep=t["prep_end"]-t["prep_start"], join=t["end"]-t["join_start"],
             wait=t["idle_end"]-t["join_start"], clear=t["end"]-t["idle_end"],
             join_busy=bool(c["join_status"] & 3))


def sample(rows, i, shape, arm, warm, window):
    c = read(rows, "CASE", "id shape arm warm src dst bytes wr_len " + POINTS + " issue_status join_status", "V6AD")
    size = SHAPES[f"dn{shape}"][0]
    expected = dict(id=i, shape=shape, arm=arm, warm=warm, src=SOURCES[shape], dst=0x600040,
                    bytes=size, wr_len=size-1)
    # issue_status precedes programming the PI. Only join_status samples
    # the transfer after LEN, so there is no exact bus completion timestamp.
    if not expected.items() <= c.items() or c["issue_status"] & 7 or c["join_status"] & 4:
        raise ValueError(f"wrong V6AD arm, geometry or PI status at {i}")
    timing(c, window)
    check = read(rows, "CHECK", "id pi_bad activation_bad dram_bad coefficient_bad guard_bad ok", "V6AD")
    if check != dict(id=i, pi_bad=0, activation_bad=0, dram_bad=0, coefficient_bad=0, guard_bad=0, ok=1):
        raise ValueError(f"failed V6AD PI, activation, DRAM, scale or guard check at {i}")
    return dict(c, check=check)


def verify(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "V6AD")
    boot = read(rows, "BOOT", "build memory schema cases", "V6AD")
    if boot != dict(build="v6ad28", memory=8388608, schema=1, cases=16):
        raise ValueError("wrong V6AD build or case count")
    if not rows or rows.popleft() != "V6AD,PLAN," + ",".join(f"{k}={v}" for k, v in PLAN.items()):
        raise ValueError("wrong V6AD plan")
    profiles, cases = [], []
    for shape in PLAN["shapes"]:
        for j, arm in enumerate(PLAN["order"]):
            i = len(cases)
            p = read(rows, "PROFILE", "id mode boot data restored fast_on fast_end fast_off window ok", "V6AD")
            check_profile(dict(p, **{"pass": p["id"]}), image, i)
            warm = int(j//2 >= PLAN["warm_pairs"])
            cases.append(sample(rows, i, int(shape), arm, warm, p["window"]))
            profiles.append(p)
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra V6AD records")
    return dict(image=image, boot=boot, plan=PLAN, mode=mode, cases=cases, profiles=profiles,
                warmup_ids=[c["id"] for c in cases if not c["warm"]],
                measured_ids=[c["id"] for c in cases if c["warm"]],
                terminal=terminal, timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.108

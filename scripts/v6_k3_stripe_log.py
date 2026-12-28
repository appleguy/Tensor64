"""V6KV and V6KC matched K3 and split V1 service under two ordered V0 stripes."""
from collections import deque
from functools import partial

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from sc64_trace import MASK, fields, uint


PLAN = dict(arms="cpllpcpcllcp", rows=64, cols=768, seam=32, k_bytes=28416, v_bytes=52224)
BOOT = dict(build="v6kvs28", memory=8388608, schema=1, cases=len(PLAN["arms"]))
END = f"V6KV,END,mode=image_c,cases={BOOT['cases']},errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
COLOR_BOOT = dict(BOOT, build="v6kvc28")
COLOR_END = END.replace("V6KV,", "V6KC,")
COLOR_FALLBACK = FALLBACK.replace("V6KV,", "V6KC,")
# Cart page offsets match b01, step 1, layer 3. V1 high arrives first.
PACKETS = {
    "k2": (0x100c1200, 0x27df00, 28416),
    "k3": (0x100c8100, 0x477f00, 28416),
    "v0": (0x100cf000, 0x641f00, 52224),
    "v1h": (0x100e0000, 0x654300, 34816),
    "v1l": (0x100dbc00, 0x64ff00, 17408),
}
CASE = ("id arm start seam_lo seam_hi seam_status hit k2_lo k2_hi k3_lo k3_hi "
        "v_first_lo v_first_hi v_last_lo v_last_hi ready end")
PI = "id part issue len join idle end status"
CHECK = "id kraw_bad kout_bad vout_bad bytes_bad guard_bad dmem_bad ok"
PROFILE = "id mode boot data restored fast_on fast_end fast_off window ok"


def _read(rows, tag, keys, *, prefix):
    row = rows.popleft().split(",") if rows else []
    values = fields(row[2:])
    if row[:2] != [prefix, tag] or list(values) != keys.split():
        raise ValueError(f"missing or invalid {prefix} {tag}")
    strings = ("mode", "part", "arm", "arms", "impl", "impls", "build", "lives", "reader", "dist")
    return {k: v if k in strings else uint(v, 32) for k, v in values.items()}


def timeline(c, pi, window):
    """Check total order in CPU issue/observation time. A hit shares one status sample."""
    k, high, low = pi
    arm = c["arm"]
    probe = {"p": k, "l": high}.get(arm)
    hit = probe is not None and not (c["seam_status"] & 3)
    if (c["seam_status"] & 4 or any(p["status"] & 4 for p in pi)
            or probe is None and c["seam_status"] or c["hit"] != int(hit)):
        raise ValueError("wrong V6KV checkpoint or PI status")
    if hit and (probe["join"], probe["status"]) != (c["seam_lo"], c["seam_status"]):
        raise ValueError("V6KV must reuse the single idle observation")

    def retire(part):
        return ([] if hit and part is probe else [part["join"]]) + [part["idle"], part["end"]]

    # K2 and V0 are resident. Before K3 can be read it must have joined.
    k3 = [c["k3_lo"], c["k3_hi"]]
    open_high = [high["issue"], high["len"]]
    high_to_low = retire(high) + [low["issue"], low["len"]]
    order = [c["start"], k["issue"], k["len"], c["k2_lo"], c["k2_hi"]]
    if arm != "p":
        order += retire(k) + k3 + open_high
    order += [c["v_first_lo"], c["v_first_hi"], c["seam_lo"], c["seam_hi"]]
    if arm == "p" and hit:
        order += retire(k) + open_high + k3
    elif hit:
        order += high_to_low
    order += [c["v_last_lo"], c["v_last_hi"]]
    if arm == "p" and not hit:
        # A busy sample resumes V immediately. K3 and V1 high then follow V.
        order += retire(k) + open_high + k3
    if arm != "l" or not hit:
        order += high_to_low
    order += retire(low) + [c["ready"], c["end"]]
    elapsed = [(v-c["start"]) & MASK for v in order]
    if (not elapsed[-1] < window < 2**31 or
            any(a >= b for a, b in zip(elapsed, elapsed[1:]))):
        raise ValueError(f"V6KV chronology or profile window at {c['id']}")
    return elapsed[-1]


def verify(lines, *, color=False):
    prefix = "V6KC" if color else "V6KV"
    read = partial(_read, prefix=prefix)
    rows = deque(lines)
    image, mode, supported = image_profile(rows, prefix)
    boot, plan = read(rows, "BOOT", " ".join(BOOT)), read(rows, "PLAN", " ".join(PLAN))
    if boot != (COLOR_BOOT if color else BOOT) or plan != PLAN:
        raise ValueError(f"wrong {prefix} plan or build")
    geometry = {}
    for part, (src, dst, size) in PACKETS.items():
        point = read(rows, "GEOM", "part src dst bytes wr_len")
        if point != dict(part=part, src=src, dst=dst, bytes=size, wr_len=size-1):
            raise ValueError(f"wrong V6KV geometry for {part}")
        geometry[part] = point
    profiles, cases = [], []
    for i, arm in enumerate(plan["arms"]):
        p = read(rows, "PROFILE", PROFILE)
        check_profile(dict(p, **{"pass": p["id"]}), image, i)
        c = read(rows, "CASE", CASE)
        pi = [read(rows, "PI", PI) for _ in range(3)]
        check = read(rows, "CHECK", CHECK)
        if ((c["id"], c["arm"]) != (i, arm)
                or [(x["id"], x["part"]) for x in pi] != [(i, "k3"), (i, "v1h"), (i, "v1l")]
                or cases and not 0 < ((c["start"]-cases[-1]["end"]) & MASK) < 2**31):
            raise ValueError(f"wrong V6KV case/transfer order at {i}")
        if check != dict(id=i, kraw_bad=0, kout_bad=0, vout_bad=0, bytes_bad=0,
                         guard_bad=0, dmem_bad=0, ok=1):
            raise ValueError(f"V6KV arithmetic or landing failure at {i}")
        cases.append(dict(c, pi=pi, check=check, total=timeline(c, pi, p["window"])))
        profiles.append(p)
    end, fallback = (COLOR_END, COLOR_FALLBACK) if color else (END, FALLBACK)
    terminal = end if supported else fallback
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra V6KV records")
    return dict(image=image, mode=mode, boot=boot, plan=plan, geometry=geometry,
                profiles=profiles, cases=cases, warmup_ids=[0, 1, 2], measured_ids=list(range(3, len(cases))),
                terminal=terminal, timing_usable=supported, units="Count")


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.193

"""Verify V6HD strip receipts. A HEAD sample bounds observation, not wire time."""
from collections import deque

from sc64_crossing_log import image_profile
from sc64_trace import MASK
import v6_head_signed_stream_log as stream


END = "V6HD,END,mode=image_c,cases=8,errors=0,restored=1"
FALLBACK = "V6HD,END,mode=fallback,cases=2,errors=0,restored=1"
ORDER = "csscsccs"
PLAN = dict(impl="p", rows=104, bands=16, bytes=1048320, jobs=8, sectors=111, sd_bytes=454656)
EXTENT = dict(file_sector=4896, lba=6888736, sectors=2048, cart=0x02000000, ok=1)
SD_FIELDS = ("id jobs stage_lo stage_hi post_lo post_hi first_lo first_hi first "
             "head_lo head_hi head polls sd_bad sd_guard ok")


def _head(raw, jobs):
    seen = (raw >> 16) & 63
    if (raw >> 28 != 8 or raw & 63 != jobs or seen > jobs
            or (seen == jobs and raw & 0x8000)):
        raise ValueError("V6HD list fault, TAIL mismatch or busy final HEAD")
    return seen


def _list(sd, case, window, physical):
    """Order modulo-32 Count edges on one short arc, including a wrap at zero."""
    jobs = PLAN["jobs"] if case["arm"] == "s" else 0
    if (sd["id"] != case["id"] or sd["jobs"] != jobs or sd["sd_bad"]
            or sd["sd_guard"] or sd["ok"] != 1 or not case["total"] < window):
        raise ValueError("V6HD SD identity, payload, guard or profile mismatch")
    if not physical:
        if any(v for k,v in sd.items() if k not in ("id","ok")):
            raise ValueError("unexpected SD activity on V6HD fallback")
        return sd

    first = _head(sd["first"], jobs)
    head = _head(sd["head"], jobs)
    if head != jobs or not sd["polls"] or (first == jobs) != (sd["polls"] == 1):
        raise ValueError("V6HD missing observed full list or invalid poll count")
    origin = sd["stage_lo"]
    t = {k:(v-origin) & MASK for k,v in sd.items() if k.endswith(("_lo","_hi"))}
    start, end = ((case[k]-origin) & MASK for k in ("start","end"))
    if not (0 < t["stage_hi"] < t["post_lo"] < t["post_hi"] < start < end
            < t["first_lo"] < t["first_hi"] <= t["head_hi"] < 1 << 31
            and end - t["post_lo"] < window < t["first_lo"] - t["stage_hi"]
            and t["head_lo"] < t["head_hi"]):
        raise ValueError("V6HD staging, TAIL, FAST window or observation out of order")
    if first == jobs:
        if any(sd["first"+s] != sd["head"+s] for s in ("","_lo","_hi")):
            raise ValueError("V6HD one observation must use the same raw sample")
    elif (t["head_lo"] - t["first_hi"] < 2343 * (sd["polls"] - 1)
          or t["first_hi"] - t["post_hi"] >= 46875000):
        raise ValueError("V6HD impossible retry cadence or expired first poll")
    return dict(sd, first_head=first, final_head=head, first_complete=first == jobs,
                stage=t["stage_hi"], post=t["post_hi"]-t["post_lo"],
                post_to_start=start-t["post_hi"], end_to_first=t["first_lo"]-end,
                end_to_observed=t["head_hi"]-end,
                post_to_observed=t["head_hi"]-t["post_lo"])


def _case(rows, i, arm, window, physical):
    # V6HD CASE.arm selects the independent SD list. The PI geometry and
    # signed oracle are always V6HS b/p. Check that selector before mapping.
    prefix = f"V6HS,CASE,id={i},arm={arm},"
    if len(rows) < 6 or not rows[0].startswith(prefix):
        raise ValueError(f"wrong V6HD case order at {i}")
    common = deque([f"V6HS,CASE,id={i},arm=b," + rows.popleft()[len(prefix):]])
    common.extend(rows.popleft() for _ in range(3))  # BAND 0, 1, 15
    sd = stream.read(rows, "SD", SD_FIELDS)
    common.append(rows.popleft())  # CHECK
    case = stream.stream(common, i, "b", "p")
    case["arm"] = arm
    case["sd"] = _list(sd, case, window, physical)
    return case


def verify(lines):
    raw = deque(lines)
    image, mode, physical = image_profile(raw, "V6HD")
    terminal = END if physical else FALLBACK
    arms = ORDER if physical else "cc"
    if not raw or raw.pop() != terminal or any(not line.startswith("V6HD,") for line in raw):
        raise ValueError("V6HD missing terminal, wrong mode or unexpected records")
    # Only dispatch to the shared signed-stream parser after checking every
    # actual prefix. Its strict field order, PI lengths and oracle still apply.
    rows = deque("V6HS" + line[4:] for line in raw)
    boot = stream.read(rows, "BOOT", "build memory schema cases")
    plan = stream.read(rows, "PLAN", "impl arms rows bands bytes jobs sectors sd_bytes")
    init = stream.read(rows, "INIT", "claim")
    if (boot != dict(build="v6hsd28", memory=8388608, schema=1, cases=len(arms))
            or plan != dict(PLAN, arms=arms) or not 0 < init["claim"] < 1 << 31):
        raise ValueError("wrong V6HD build, geometry or claim")
    extent = None
    if physical:
        extent = stream.read(rows, "EXTENT", "file_sector lba sectors cart ok")
        if extent != EXTENT:
            raise ValueError("V6HD SD window mismatch")
    profiles, cases, transport_profiles, transport = [], [], [], []
    for i, arm in enumerate(arms):
        p = stream.profile(rows, image, "case", i)
        profiles.append(p)
        cases.append(_case(rows, i, arm, p["window"], physical))
    for i in range(plan["bands"]):
        transport_profiles.append(stream.profile(rows, image, "transport", i))
        r = stream.read(rows, "TRANSPORT", "id arm b src dst bytes wr_len alias_changed bad")
        expected = dict(stream.packet("b", i), id=i, arm="b", bad=0)
        if not expected.items() <= r.items() or not 0 < r["alias_changed"] <= 8*(r["bytes"]//stream.TILE):
            raise ValueError(f"wrong V6HD transport or alias test at {i}")
        transport.append(r)
    if rows:
        raise ValueError("extra V6HD results")
    return dict(boot=boot, mode=mode, image=image, plan=plan, init=init, extent=extent,
                cases=cases, profiles=profiles, transport_profiles=transport_profiles,
                transport=transport, terminal=terminal, timing_usable=physical, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.179

"""Verify V6QX ordered layer sweeps across both KV blocks and the c34 control."""
from collections import deque
from functools import partial

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from v6_k3_stripe_log import PROFILE, _read
from v6_qkv_layer_log import sample
from v6_qkv_owned_log import claim


END = "V6QX,END,mode=image_c,cases=46,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
BOOT = dict(build="v6qx28", memory=8388608, schema=1, cases=46)
PLAN = dict(layer=3, lives="4/16/32/34/48/64/65/96/127/128", passes=4, diag_first=44,
            low=0x15d3e0, high=0x0b9420, qkv_lens=24, qkv_bytes=611328, o_lens=13, o_bytes=312576)
read = partial(_read, prefix="V6QX")


def sweep():
    """Pair the tiled t34 with the fixed c34 in each of four mirrored passes."""
    forward = [(int(n), "t") for n in PLAN["lives"].split("/")]
    forward.insert(4, (34, "c"))
    return (forward + forward[::-1])*2 + [(34, "t"), (65, "t")]


def verify(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "V6QX")
    boot = read(rows, "BOOT", " ".join(BOOT))
    plan = read(rows, "PLAN", " ".join(PLAN))
    if boot != BOOT or plan != PLAN:
        raise ValueError("wrong V6QX build or layout")
    lease = claim(rows, "V6QX", extra="heap vi frame")
    if (lease["frame"] != 81920 or not 0 < lease["vi"]
            or not lease["vi"]+lease["frame"] <= lease["heap"] <= plan["high"]-64):
        raise ValueError("V6QX heap or VI outside guarded lease")
    preflight = read(rows, "PREFLIGHT", "raw_words raw_bad guard_bad ok")
    if preflight != dict(raw_words=384, raw_bad=0, guard_bad=0, ok=1):
        raise ValueError("V6QX Q0 preflight failed")

    previous = lease["scratch_end"]
    profiles, cases = [], []
    first = plan["diag_first"]
    for i, (live, reader) in enumerate(sweep()):
        p = read(rows, "PROFILE", PROFILE)
        check_profile(dict(p, **{"pass": p["id"]}), image, i)
        c = sample(rows, i, "r", previous, p["window"], "V6QX", diag_first=first,
                   seed=int(i >= first//2), extra=dict(live=live, reader=reader))
        profiles.append(p)
        cases.append(c)
        previous = c["end"]
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra V6QX records")
    return dict(image=image, mode=mode, boot=boot, plan=plan, lease=lease, preflight=preflight,
                profiles=profiles, cases=cases, measured_ids=list(range(first)),
                diagnostic_ids=list(range(first, boot["cases"])), terminal=terminal,
                timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.257

"""Verify V6QX context controls and V6QD distribution pairs across both KV blocks."""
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
DISTRIBUTION_BOOT = dict(BOOT, build="v6qd28", cases=84)
DISTRIBUTION_PLAN = dict(PLAN, diag_first=80)
DISTRIBUTION_END = "V6QD,END,mode=image_c,cases=84,errors=0,restored=1"
DISTRIBUTION_FALLBACK = DISTRIBUTION_END.replace("image_c", "fallback")
# Off-clock scalar census for the fixed V6QD inputs. The original q comes
# from the V6QX fixture and r from v6_qkv_distribution/calibrate.py (-6/+4).
# Each entry is (skip, far, wide). Wide is a subset of far. Both seeds
# produce exactly one maximum per head for both distributions.
CENSUS = {
    "q": {4: (26, 8, 8), 16: (110, 70, 69), 32: (222, 150, 150), 34: (236, 159, 159),
          48: (334, 230, 230), 64: (446, 308, 306), 65: (453, 312, 311),
          96: (670, 469, 469), 127: (887, 625, 623), 128: (894, 629, 629)},
    "r": {4: (0, 29, 27), 16: (0, 166, 160), 32: (0, 354, 340), 34: (0, 375, 363),
          48: (0, 544, 524), 64: (0, 742, 727), 65: (0, 757, 745),
          96: (0, 1132, 1121), 127: (0, 1506, 1499), 128: (0, 1510, 1497)},
}


def sweep():
    """Pair the tiled t34 with the fixed c34 in each of four mirrored passes."""
    forward = [(int(n), "t") for n in PLAN["lives"].split("/")]
    forward.insert(4, (34, "c"))
    return (forward + forward[::-1])*2 + [(34, "t"), (65, "t")]


def distribution_sweep():
    """Mirror each (live, distribution) block and keep the four diagnostics separate."""
    lives = [int(n) for n in PLAN["lives"].split("/")]
    forward = [(n, "t", d) for n in lives for d in "qr"]
    return (forward + forward[::-1])*2 + [(n, "t", d) for n in (34, 65) for d in "qr"]


def check_branch(c):
    """BRANCH describes the off-clock scalar input, not a measured expf duration."""
    skip, far, wide = CENSUS[c["dist"]][c["live"]]
    if c["branch"] != dict(id=c["id"], terms=12*c["live"], skip=skip, zero=12, far=far, wide=wide):
        raise ValueError(f"wrong V6QD softmax census at {c['id']}")


def verify(lines, *, distribution=False):
    prefix = "V6QD" if distribution else "V6QX"
    read = partial(_read, prefix=prefix)
    expected_boot, expected_plan = (DISTRIBUTION_BOOT, DISTRIBUTION_PLAN) if distribution else (BOOT, PLAN)
    order = distribution_sweep() if distribution else [(n, reader, None) for n, reader in sweep()]
    rows = deque(lines)
    image, mode, supported = image_profile(rows, prefix)
    boot = read(rows, "BOOT", " ".join(BOOT))
    plan = read(rows, "PLAN", " ".join(PLAN))
    if boot != expected_boot or plan != expected_plan:
        raise ValueError(f"wrong {prefix} build or layout")
    lease = claim(rows, prefix, extra="heap vi frame")
    if (lease["frame"] != 81920 or not 0 < lease["vi"]
            or not lease["vi"]+lease["frame"] <= lease["heap"] <= plan["high"]-64):
        raise ValueError(f"{prefix} heap or VI outside guarded lease")
    preflight = read(rows, "PREFLIGHT", "raw_words raw_bad guard_bad ok")
    if preflight != dict(raw_words=384, raw_bad=0, guard_bad=0, ok=1):
        raise ValueError(f"{prefix} Q0 preflight failed")

    previous = lease["scratch_end"]
    profiles, cases = [], []
    first = plan["diag_first"]
    for i, (live, reader, dist) in enumerate(order):
        p = read(rows, "PROFILE", PROFILE)
        check_profile(dict(p, **{"pass": p["id"]}), image, i)
        extra = dict(live=live, reader=reader)
        if distribution:
            extra["dist"] = dist
        c = sample(rows, i, "r", previous, p["window"], prefix, diag_first=first,
                   seed=int(i >= first//2), extra=extra)
        if distribution:
            check_branch(c)
        profiles.append(p)
        cases.append(c)
        previous = c["end"]
    end, fallback = (DISTRIBUTION_END, DISTRIBUTION_FALLBACK) if distribution else (END, FALLBACK)
    terminal = end if supported else fallback
    if list(rows) != [terminal]:
        raise ValueError(f"incomplete or extra {prefix} records")
    return dict(image=image, mode=mode, boot=boot, plan=plan, lease=lease, preflight=preflight,
                profiles=profiles, cases=cases, measured_ids=list(range(first)),
                diagnostic_ids=list(range(first, boot["cases"])), terminal=terminal,
                timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.257
# V6QD · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.276

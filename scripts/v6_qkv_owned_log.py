"""Validate V6QO cache ownership and the grouped 24-cut QKV return."""
from collections import deque
from functools import partial

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from sc64_trace import MASK
from v6_k3_stripe_log import PROFILE, _read
from v6_qkv_train_log import diagnostics


END = "V6QO,END,mode=image_c,cases=10,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
BOOT = dict(build="v6qo28", memory=8388608, schema=1, cases=10)
PLAN = dict(arms="frrfrffrfr", diag_first=8, layer=3, live=34, qk=16, v=4, groups=8, lens=24, bytes=611328)
LEASE = "start land_end scratch_end land_lines scratch_lines"
PRE = "id seed q_lo q_hi v_lo v_hi pi_lo pi_hi q_status v_status q_lines v_lines"
CASE = "id arm diag start end lens bytes qk_mask v_mask o_ready out_ready weight_lines"
CHECK = "id raw_bad qk_bad v_bad bytes_bad guard_bad dmem_bad o_meta_bad ok"
read = partial(_read, prefix="V6QO")


def claim(rows, prefix="V6QO", *, extra=""):
    # The lease is paid once for five guarded landings and 24 KiB of
    # scratch. Its brackets do not include heap allocation or preflight.
    x = _read(rows, "LEASE", f"{LEASE} {extra}", prefix=prefix)
    land = (x["land_end"]-x["start"]) & MASK
    total = (x["scratch_end"]-x["start"]) & MASK
    lines = (28416+4*52224+10*64)//16, (0x5f4000-0x5ee000)//16
    if (x["land_lines"], x["scratch_lines"]) != lines or not 0 < land < total < 2**31:
        raise ValueError(f"wrong {prefix} lease coverage or clocks")
    return dict(x, land=land, scratch=total-land, total=total)


def preload(x, i, full, previous, start, prefix="V6QO", *, seed=None):
    # PRE prints Q before V, but executes V maintenance first. PI includes
    # both V0 and Q0. The two status samples are taken just after launch.
    order = [previous, x["v_lo"], x["v_hi"], x["q_lo"], x["q_hi"], x["pi_lo"], x["pi_hi"], start]
    offsets = [(t-previous) & MASK for t in order]
    if seed is None:
        seed = int(i >= 4)
    if ((x["id"], x["seed"], x["q_lines"], x["v_lines"]) != (i, seed, 48, 3264 if full else 512)
            or (x["q_status"] | x["v_status"]) & 4 or offsets[-1] >= 2**31
            or any(a >= b for a, b in zip(offsets, offsets[1:]))):
        raise ValueError(f"wrong {prefix} maintenance or preload at {i}")
    _, v0, v1, q0, q1, pi0, pi1, begin = offsets
    return dict(x, v=v1-v0, q=q1-q0, maintenance=v1-v0+q1-q0, pi=pi1-pi0,
                gaps=q0-v1+pi0-q1, total=pi1-v0, to_case=begin-pi1)


def verify(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "V6QO")
    boot = read(rows, "BOOT", " ".join(BOOT))
    plan = read(rows, "PLAN", " ".join(PLAN))
    if boot != BOOT or plan != PLAN:
        raise ValueError("wrong V6QO build or plan")
    lease = claim(rows)
    preflight = read(rows, "PREFLIGHT", "raw_words raw_bad guard_bad ok")
    if preflight != dict(raw_words=384, raw_bad=0, guard_bad=0, ok=1):
        raise ValueError("V6QO Q0 raw preflight failed")

    previous = lease["scratch_end"]
    profiles, cases = [], []
    for i, arm in enumerate(plan["arms"]):
        p = read(rows, "PROFILE", PROFILE)
        check_profile(dict(p, **{"pass": p["id"]}), image, i)
        pre = read(rows, "PRE", PRE)
        c = read(rows, "CASE", CASE)
        pre = preload(pre, i, arm == "f", previous, c["start"])
        total = (c["end"]-c["start"]) & MASK
        expected = dict(id=i, arm=arm, diag=int(i >= plan["diag_first"]), lens=24, bytes=611328,
                        qk_mask=0xffff, v_mask=15, o_ready=1, out_ready=1,
                        weight_lines=10560 if arm == "f" else 0)
        if not expected.items() <= c.items() or not 0 < total < p["window"] < 2**31:
            raise ValueError(f"wrong V6QO masks, ownership, output or clocks at {i}")
        pi, qk, v = diagnostics(rows, "V6QO", c, "t")
        check = read(rows, "CHECK", CHECK)
        if check != dict(id=i, raw_bad=0, qk_bad=0, v_bad=0, bytes_bad=0, guard_bad=0,
                         dmem_bad=0, o_meta_bad=0, ok=1):
            raise ValueError(f"V6QO output, last raw slab, O0 metadata or guard failure at {i}")
        # Publishing the output is inside CASE. Its first O0 metadata
        # consumer is checked outside CASE and inside the profile window.
        cases.append(dict(c, total=total, pre=pre, pi=pi, qk=qk, v=v, check=check))
        profiles.append(p)
        previous = c["end"]
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra V6QO records")
    return dict(image=image, mode=mode, boot=boot, plan=plan, lease=lease, preflight=preflight,
                profiles=profiles, cases=cases, measured_ids=list(range(8)), diagnostic_ids=[8, 9],
                terminal=terminal, timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.231
# V6QL · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.240

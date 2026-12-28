"""Verify V6HP signed Q6 dual-tile and autonomous-strip head receipts."""
from collections import deque

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from sc64_trace import fields, uint
from v6_consumer_pi_log import check_pi
from v6_signed_pi_log import POINTS


END = "V6HP,END,mode=image_c,cases=16,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
PLAN = dict(impl="dppddppdpddppddp", arms="iiiiaaaaaaaaiiii", rows=104, tiles=39,
            cart=0x100a1000, dram=0x00600040)
SIZE = PLAN["tiles"] * 1680
STRINGS = {"mode", "build", "impl", "arms", "shape", "scale", "arm"}


def read(rows, tag, keys):
    parts = rows.popleft().split(",") if rows else []
    data = fields(parts[2:])
    if parts[:2] != ["V6HP", tag] or list(data) != keys.split():
        raise ValueError(f"missing or malformed V6HP {tag}")
    return {k: v if k in STRINGS else uint(v, 32) for k, v in data.items()}


def sample(rows, i, impl, arm):
    c = read(rows, "CASE", "id shape scale impl arm warm tiles bytes setup imem issue work tail total")
    expected = dict(id=i, shape="head6", scale="signed", impl=impl, arm=arm, warm=int(i != 0),
                    tiles=PLAN["tiles"], bytes=SIZE if arm == "a" else 0)
    # Both kernels reload IMEM within setup, before the measured PI/work window.
    if not expected.items() <= c.items() or not 0 < c["imem"] < c["setup"] < 2**31:
        raise ValueError(f"wrong V6HP identity, setup or geometry at {i}")
    stamp = read(rows, "STAMP", "id " + " ".join(POINTS))
    t = [(stamp[k] - stamp["start"]) % 2**32 for k in POINTS]
    if stamp["id"] != i or t[-1] >= 2**31 or any(a >= b for a, b in zip(t, t[1:])):
        raise ValueError(f"wrong V6HP Count ordering at {i}")
    _, start, prime, tail, sp, done, end = t
    if (c["issue"], c["work"], c["tail"], c["total"]) != (start, done-start, end-done, end):
        raise ValueError(f"V6HP raw Count mismatch at {i}")
    # On p, the last strip releases prefixes of 4 and 9 tiles before HALT.
    # Only its last four CPU reductions remain in drain. CASE.tail is after work.
    c.update(stamp=stamp, prime=prime-start, body=tail-prime, drain=sp-tail, epilogue=done-sp)
    pi = read(rows, "PI", "id wr_len len len_end first last final busy busy_lo idle_hi")
    check_pi(c, pi, end, len_end="len_end")
    if pi["wr_len"] != max(0, c["bytes"]-1) or (not pi["last"] & 3 and pi["last"] != pi["final"]):
        raise ValueError(f"wrong V6HP PI length or completion at {i}")
    check = read(rows, "CHECK", "id raw logits raw_bad logit_bad guard_bad dmem_bad input_bad pi_bad ok")
    if check != dict(id=i, raw=PLAN["tiles"]*8, logits=PLAN["rows"], raw_bad=0, logit_bad=0,
                     guard_bad=0, dmem_bad=0, input_bad=0, pi_bad=0, ok=1):
        raise ValueError(f"V6HP output, input, DMEM or PI failure at {i}")
    return dict(c, pi=pi, check=check)


def verify(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "V6HP")
    boot = read(rows, "BOOT", "build memory schema cases")
    if boot != dict(build="v6headpipe28", memory=8388608, schema=1, cases=16):
        raise ValueError("wrong V6HP build or case count")
    plan = read(rows, "PLAN", "impl arms rows tiles cart dram")
    if plan != PLAN:
        raise ValueError("wrong V6HP plan")
    prep = read(rows, "PREP", "shape scale bytes repack act setup")
    if ((prep["shape"], prep["scale"], prep["bytes"]) != ("head6", "signed", SIZE)
            or not all(0 < prep[k] < 2**31 for k in ("repack", "act", "setup"))):
        raise ValueError("wrong V6HP signed preparation")
    profiles, cases = [], []
    for i, (impl, arm) in enumerate(zip(plan["impl"], plan["arms"])):
        p = read(rows, "PROFILE", "id mode boot data restored fast_on fast_end fast_off window ok")
        check_profile(dict(p, **{"pass": p["id"]}), image, i)
        c = sample(rows, i, impl, arm)
        if not c["total"] < p["window"] < 2**31:
            raise ValueError(f"wrong V6HP profile window at {i}")
        profiles.append(p)
        cases.append(c)
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra V6HP results")
    return dict(boot=boot, mode=mode, image=image, plan=plan, preparation={"head6/signed": prep},
                profiles=profiles, cases=cases, terminal=terminal, timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.93

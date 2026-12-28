"""Verify ordered rotary phases and K/V insertion on the twelve-layer V6 guest."""
from collections import deque
from functools import partial
from itertools import product

from sc64_crossing_log import read as parse
from sc64_trace import MASK


POSITIONS = (0, 31, 63, 64, 127)
BOOT = dict(build="v6pa28", schema=1, ctx=128, heads=12, kv=4, dim=64, count_hz=46875000, cases=80)
PLAN = dict(pos="/".join(map(str, POSITIONS)), lastq="1/0", arms="rhfssfhr", layers=12)
END = "V6PA,END,cases=80,errors=0"
read = partial(parse, prefix="V6PA")


def sample(rows, i, pos, lastq, arm):
    layers = []
    for layer in range(PLAN["layers"]):
        t = read(rows, "TIME", "id layer q build start phase end")
        q = int(layer < PLAN["layers"] - 1 or lastq)
        build = int(layer == 0 or arm == "r")
        if (t["id"], t["layer"], t["q"], t["build"]) != (i, layer, q, build):
            raise ValueError(f"wrong V6PA layer or phase selection at {i}/{layer}")
        wall = (t["end"] - t["start"]) & MASK
        phase = (t["phase"] - t["start"]) & MASK
        if not 0 < phase < wall < 2**31:
            raise ValueError(f"invalid V6PA Count order at {i}/{layer}")
        layers.append(dict(t, phase_count=phase, rotate_append=wall-phase, wall=wall))
    check = read(rows, "CHECK", "id pos lastq arm q_bad kv_bad guard_bad phase_bad ok")
    if check != dict(id=i, pos=pos, lastq=lastq, arm=arm, q_bad=0, kv_bad=0,
                     guard_bad=0, phase_bad=0, ok=1):
        raise ValueError(f"failed V6PA numerical or placement check at {i}")
    # Preparation between layers is synthetic. Only charge the measured intervals.
    return dict(check, layers=layers, **{key: sum(t[key] for t in layers)
                                       for key in ("phase_count", "rotate_append", "wall")})


def verify(lines):
    rows = deque(lines)
    for tag, expected in (("BOOT", BOOT), ("PLAN", PLAN)):
        if not rows or rows.popleft() != f"V6PA,{tag}," + ",".join(f"{k}={v}" for k, v in expected.items()):
            raise ValueError(f"wrong V6PA {tag}")
    order = product(POSITIONS, (1, 0), PLAN["arms"])
    cases = [sample(rows, i, *args) for i, args in enumerate(order)]
    if len(cases) != BOOT["cases"] or list(rows) != [END]:
        raise ValueError("incomplete or extra V6PA results")
    return dict(boot=BOOT, plan=PLAN, cases=cases, terminal=END, timing_usable=False, units="Count")


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.119

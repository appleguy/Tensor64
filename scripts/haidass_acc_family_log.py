"""Check the resident HAF family. Only the hardware runner can price it."""
from collections import deque

from sc64_trace import fields, uint


END = "HAF,END,shapes=3,cases=30,errors=0,pi_idle=1"
BOOT = dict(build="haf28r1", memory=8388608, schema=1, shapes=3, cases=30)
ARMS = "ababbabaab"
LAYOUT = "outputs k dram act sums out bytes sp_bytes requests"
SHAPES = {
    "w": (224, 512, 6962928, 7507952, 7508976, 7494640, 57792, 90176, 417),
    "m": (192, 512, 7309680, 7507952, 7508976, 7500016, 49536, 77312, 358),
    "l": (64, 1664, 7359216, 7507952, 7511280, 7511392, 53664, 81728, 338),
}
STAMPS = "setup0 setup1 sp0 issued sp1"


def read(rows, tag, keys):
    parts = rows.popleft().split(",") if rows else []
    values = fields(parts[2:])
    if parts[:2] != ["HAF", tag] or list(values) != keys.split():
        raise ValueError(f"missing or invalid HAF {tag}")
    return {k: v if k in ("build", "shape", "arms", "arm") else uint(v, 32) for k, v in values.items()}


def sample(rows, i, plan, j, previous):
    shape, arm = plan["shape"], ARMS[j]
    case = read(rows, "CASE", "id shape arm warmup imem setup submit wait total")
    imem = (1608 if arm == "a" else 1848) + (0 if shape == "l" else 8)
    if (case["id"], case["shape"], case["arm"], case["warmup"], case["imem"]) != (
            i, shape, arm, int(j < 2), imem):
        raise ValueError(f"wrong HAF command or warmup at {i}")
    stamp = read(rows, "STAMP", "id " + STAMPS)
    t = [(stamp[k] - stamp["setup0"]) % 2**32 for k in STAMPS.split()]
    if (stamp["id"] != i or not all(x < y for x, y in zip(t, t[1:])) or t[-1] >= 2**31
            or previous is not None and not 0 < (stamp["setup0"] - previous) % 2**32 < 2**31):
        raise ValueError(f"wrong HAF endpoint order at {i}")
    _, setup, start, issued, end = t
    if (case["setup"], case["submit"], case["wait"], case["total"]) != (
            setup, issued-start, end-issued, end-start):
        raise ValueError(f"HAF duration disagrees with raw Count at {i}")
    io = read(rows, "IO", "id pi0 pi1 before after")
    if (io["id"] != i or (io["pi0"] | io["pi1"]) & 7
            or io["before"] & 0xd != 1 or io["after"] & 0xf != 3):
        raise ValueError(f"HAF PI status, SP halt or BREAK failed at {i}")
    check = read(rows, "CHECK", "id words out_bad carrier_bad guard_bad act_bad dmem_bad imem_bad ok")
    if check != dict(id=i, words=plan["rows"]*plan["outputs"], out_bad=0, carrier_bad=0,
                     guard_bad=0, act_bad=0, dmem_bad=0, imem_bad=0, ok=1):
        raise ValueError(f"HAF output, carrier, guard, activation or SP memory failure at {i}")
    return dict(case, stamp=stamp, io=io, check=check)


def verify(lines):
    rows = deque(lines)
    boot = read(rows, "BOOT", "build memory schema shapes cases")
    if boot != BOOT:
        raise ValueError("wrong HAF boot")
    plans, cases = [], []
    for shape, layout in SHAPES.items():
        plan = read(rows, "PLAN", "shape arms rows outputs k dram act sums out pitch bytes sp_bytes requests")
        if plan != dict(zip(LAYOUT.split(), layout), shape=shape, arms=ARMS, rows=4, pitch=26880):
            raise ValueError(f"wrong HAF layout for {shape}")
        plans.append(plan)
        for j in range(len(ARMS)):
            previous = cases[-1]["stamp"]["sp1"] if cases else None
            cases.append(sample(rows, len(cases), plan, j, previous))
    if list(rows) != [END]:
        raise ValueError("incomplete or extra HAF records")
    return dict(boot=boot, plans=plans, cases=cases, terminal=END, timing_usable=False, units="Count",
                warmup_ids=[c["id"] for c in cases if c["warmup"]],
                measured_ids=[c["id"] for c in cases if not c["warmup"]])


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.67

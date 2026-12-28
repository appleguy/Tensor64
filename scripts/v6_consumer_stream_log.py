"""Validate V6S bank ownership, tile counts and the raw boundaries of each run."""
from collections import deque
from functools import partial

from sc64_trace import fields, uint
from v6_consumer_log import dimensions, read as parse


BOOT = "V6S,BOOT,build=v6strm27,memory=8388608"
PLAN = "V6S,PLAN,shapes=gate4/dn4/dn6,q4=sddsdssd,q6=ssss,cases=20,pi=0"
END = "V6S,END,cases=20,errors=0"
ARMS = dict(gate4="sddsdssd", dn4="sddsdssd", dn6="ssss")
DMEM_FIELDS = "a0 a1 w0 w1 o0 o1 act tile out const cfg".split()
DMEM = {
    "s4": (0, 0, 0x640, 0, 0xe00, 0, 528, 1152, 64, 0xfa0, 0xfc0),
    "d4": (0x10, 0x230, 0x640, 0xad0, 0x460, 0x4b0, 528, 1152, 64, 0xfa0, 0xfc0),
    "s6": (0, 0, 0x240, 0, 0xf60, 0, 288, 1664, 32, 0xfa0, 0xfc0),
}
read = partial(parse, prefix="V6S")


def placement(rows, kind, *, prefix="V6S", placements=DMEM):
    row = rows.popleft().split(",") if rows else []
    parsed = fields(row[2:])
    if (row[:2] != [prefix, "DMEM"] or parsed.pop("kind", None) != kind
            or set(parsed) != set(DMEM_FIELDS)):
        raise ValueError(f"missing or malformed {prefix} placement")
    result = {k:uint(v, 32) for k,v in parsed.items()}
    if tuple(result[k] for k in DMEM_FIELDS) != placements[kind]:
        raise ValueError(f"unexpected DMEM placement for {kind}")
    return result


def stamps(rows, case):
    s = read(rows, "STAMP", "id start prime_end tail_start end")
    if s["id"] != case["id"] or not 0 < case["wall"] < 2**31:
        raise ValueError("invalid V6S stamp or elapsed time")
    for name,left,right in (("prime","start","prime_end"), ("body","prime_end","tail_start"),
                            ("tail","tail_start","end"), ("wall","start","end")):
        if not case[name] or (s[right]-s[left]) % 2**32 != case[name]:
            raise ValueError(f"V6S {name} disagrees with raw Count")
    if case["prime"] + case["body"] + case["tail"] != case["wall"]:
        raise ValueError("inconsistent V6S partition")
    return s


def verify(lines):
    rows = deque(lines)
    if len(rows) < 2 or rows.popleft() != BOOT or rows.popleft() != PLAN:
        raise ValueError("unexpected V6S build or plan")
    dmem = {kind:placement(rows, kind) for kind in DMEM}
    preparation, cases = {}, []
    for shape,arms in ARMS.items():
        prep,case,check = dimensions(shape)
        del prep["matrices"]
        p = read(rows, "PREP", "shape rows cols native packed repack act setup")
        if not prep.items() <= p.items() or any(not 0 < p[k] < 2**31 for k in ("repack","act","setup")):
            raise ValueError("invalid V6S consumer preparation")
        preparation[shape] = p
        for j,arm in enumerate(arms):
            i = len(cases)
            c = read(rows, "CASE", "id shape arm warm tiles acts in out launches prime body tail wall")
            expected = dict(case, id=i, arm=arm, warm=int(j == 0),
                            acts=p["cols"]//256, launches=case["tiles"])
            if not expected.items() <= c.items():
                raise ValueError(f"wrong V6S arm or geometry at {i}")
            c["stamp"] = stamps(rows, c)
            q = read(rows, "CHECK", "id raw logits guards dmem input errors ok")
            if q != dict(check, id=i, dmem=0, input=0):
                raise ValueError(f"V6S integrity check failed at {i}")
            cases.append(c)
    if list(rows) != [END]:
        raise ValueError("incomplete or extra V6S results")
    return dict(boot=BOOT, dmem=dmem, preparation=preparation, cases=cases, terminal=END,
                timing_usable=False, units="Count, resident inputs with PI idle")


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.17

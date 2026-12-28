"""Check the SOL5 resident projection and prior-row attention comparison."""
from collections import deque
from functools import partial

from sc64_crossing_log import read as parse_fields
from sc64_trace import MASK, fields, uint

PLAN = "SUBMIT,PLAN,cases=16,reps=8,cols=512,channels=64,ctx=128"
END = "SUBMIT,END,cases=16,errors=0"
REPS = 8
SHAPES = ((32,16), (32,32), (224,16), (224,32))
ORDER = ("serial","overlap","overlap","serial")
TIME = "id rep start setup submit flush cpu_lo cpu_hi join_lo join_hi unpack scale end"
CHECK = "id dots scores dot_bad scale_bad score_bad guards ok"
read = partial(parse_fields, prefix="SUBMIT")


def elapsed(sample, arm):
    """Wrap Count once. All execution and handoff intervals must telescope."""
    blocks = ("cpu","join") if arm == "overlap" else ("join","cpu")
    first, second = blocks
    keys = ("start","setup","submit","flush",first+"_lo",first+"_hi",
            second+"_lo",second+"_hi","unpack","scale","end")
    names = ("setup","submit","flush","before",first,"between",second,
             "unpack","scale","drain")
    spans = {name:(sample[b]-sample[a]) & MASK
             for name,a,b in zip(names,keys[:-1],keys[1:],strict=True)}
    total = (sample["end"]-sample["start"]) & MASK
    if (sum(spans.values()) != total or not 0 < total < 2**31
            or min(spans["cpu"],spans["join"],spans["submit"]) <= 0):
        raise ValueError("invalid submit, join or CPU chronology")
    return dict(spans,total=total)


def verify(lines):
    records = deque(lines)
    boot = records.popleft().split(",") if records else []
    meta = fields(boot[2:])
    if (boot[:2] != ["SUBMIT","BOOT"] or set(meta) != {"build","memory","overlay"}
            or meta["build"] != "sol5sub27" or uint(meta["memory"],32) != 8 << 20
            or not uint(meta["overlay"],32)):
        raise ValueError("wrong SOL5 submit build or memory")
    if not records or records.popleft() != PLAN:
        raise ValueError("wrong submit plan")
    cases = []
    previous = None
    for rows,live in SHAPES:
        for arm in ORDER:
            i = len(cases)
            case = read(records,"CASE","id rows live arm")
            if case != dict(id=i,rows=rows,live=live,arm=arm):
                raise ValueError(f"wrong submit geometry or order at {i}")
            samples = []
            for rep in range(REPS):
                stamp = read(records,"TIME",TIME)
                if (stamp["id"],stamp["rep"]) != (i,rep):
                    raise ValueError(f"wrong sample at {i}/{rep}")
                if previous is not None and ((stamp["start"]-previous)&MASK) >= 2**31:
                    raise ValueError("overlapping submit samples")
                stamp["elapsed"] = elapsed(stamp,arm)
                samples.append(stamp)
                previous = stamp["end"]
            check = read(records,"CHECK",CHECK)
            if check != dict(id=i,dots=rows*REPS,scores=live*REPS,dot_bad=0,
                             scale_bad=0,score_bad=0,guards=0,ok=1):
                raise ValueError(f"failed dot, scale, QK or guard check at {i}")
            cases.append(dict(case,samples=samples,check=check))
    if list(records) != [END]:
        raise ValueError("bad submit terminal or unexpected rows")
    # Identical guest text in emulation. Only an actual capture identifies the clock.
    return dict(boot=meta, cases=cases, terminal=END, timing_usable=False,
                units="CP0 Count from setup entry through the final drain")

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.54

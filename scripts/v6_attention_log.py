"""Check V6 reference versus shared-KV attention inside the capture and offline."""
from collections import deque
from functools import partial

from sc64_crossing_log import read as parse_fields
from sc64_trace import MASK

BOOT = "ATTN,BOOT,build=v6attn1,ctx=128,heads=12,kv=4,dim=64,count_hz=46875000"
END = "ATTN,END,cases=64,errors=0"
LIVE = (4,8,16,32,64,96,127,128)
ORDER = ("scalar","grouped","grouped","scalar")
TIME = "live mode rep arm start end wall qk soft av groups bad"
read = partial(parse_fields, prefix="ATTN")


def verify(relevant):
    rows = deque(relevant)
    if not rows or rows.popleft() != BOOT:
        raise ValueError("wrong V6 attention build or dimensions")
    cases, brackets = [], []
    for n in LIVE:
        cal = read(rows, "CAL", "live pre_min pre_max post_min post_max")
        if (cal["live"] != n or cal["pre_min"] > cal["pre_max"] or
                cal["post_min"] > cal["post_max"]):
            raise ValueError(f"bad empty brackets at {n}")
        brackets.append(cal)
        for mode in ("lean", "stamped"):
            for i, arm in enumerate(ORDER):
                t = read(rows, "TIME", TIME)
                if (t["live"],t["mode"],t["rep"],t["arm"],t["bad"]) != (n,mode,i,arm,0):
                    raise ValueError(f"wrong order or changed result at {n}/{mode}/{i}")
                if not 0 < t["wall"] < (1<<31) or (t["end"]-t["start"]) & MASK != t["wall"]:
                    raise ValueError("bad wall bracket")
                stages = t["qk"], t["soft"], t["av"]
                if mode == "lean":
                    if any(stages) or t["groups"]:
                        raise ValueError("stamps inside lean case")
                elif (t["groups"] != (12 if arm == "scalar" else 4)
                      or not all(stages) or sum(stages) > t["wall"]):
                    raise ValueError("invalid attention stage coverage")
                cases.append(t)
    if list(rows) != [END]:
        raise ValueError("extra or incomplete attention cases")
    return dict(boot=BOOT, brackets=brackets, cases=cases, terminal=END,
                timing_usable=False, units="CP0 Count after KV append")


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24

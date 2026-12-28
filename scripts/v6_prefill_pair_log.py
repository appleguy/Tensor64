"""Check two-position Q4 prefill with and without shared tiles."""
from collections import deque
from functools import partial

from v6_consumer_log import read as parse
from v6_scale_real_log import timing


BOOT = "V6M,BOOT,build=v6pair27,memory=8388608"
PLAN = "V6M,PLAN,shapes=gate4/up4/dn4,arms=s/r/r/s,diag=s/r,rows=2,pi=0"
END = "V6M,END,cases=18,errors=0"
read = partial(parse, prefix="V6M")


def verify(lines):
    rows = deque(lines)
    if len(rows) < 2 or rows.popleft() != BOOT or rows.popleft() != PLAN:
        raise ValueError("unexpected V6M build or plan")
    cases = []
    for shape,slabs in (("gate4",3), ("up4",3), ("dn4",2)):
        tiles = 16 * slabs
        for j,arm in enumerate("srrssr"):
            i = len(cases)
            c = read(rows,"CASE","id shape arm diag tiles acts weights returns "
                                 "start prime_end tail_start end")
            expect = dict(id=i, shape=shape, arm=arm, diag=int(j>=4), tiles=tiles,
                          acts=2*slabs, weights=tiles//2 if arm=="r" else tiles, returns=tiles)
            if not expect.items() <= c.items():
                raise ValueError(f"wrong V6M arm or DMA accounting at {i}")
            timing(c)
            c["first_in_shape"] = j == 0
            check = read(rows,"CHECK","id raw logits errors rd dm input")
            if check != dict(id=i, raw=tiles*16, logits=128, errors=0, rd=0, dm=0, input=0):
                raise ValueError(f"V6M oracle, input or guards failed at {i}")
            c["check"] = check
            if c["diag"]:
                waits = read(rows,"WAIT","id full full_n join join_n")
                if (waits["id"] != i or waits["full"] + waits["join"] > c["wall"]
                        or any(waits[k+"_n"] > waits[k] or (waits[k] and not waits[k+"_n"])
                               for k in ("join","full"))):
                    raise ValueError(f"inconsistent V6M wait counters at {i}")
                c["wait"] = waits
            cases.append(c)
    if list(rows) != [END]:
        raise ValueError("incomplete or extra V6M results")
    return dict(boot=BOOT, plan=PLAN, cases=cases, terminal=END, timing_usable=False,
                units="Count per two rows, PI idle. Diagnostics include timestamps.")


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.37

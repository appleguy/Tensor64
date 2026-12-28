"""Check matched Q6 metadata trials and the signed scale edge panel."""
from collections import deque
from functools import partial

from v6_consumer_log import read as parse
from v6_consumer_stream_log import DMEM as STREAM_DMEM, placement


BOOT = "V6Q,BOOT,build=v6scale27,memory=8388608"
PLAN = ("V6Q,PLAN,shapes=dn6/head6,arms=h1/i1/i2/h2/h2/i2/i1/h1,"
        "edge=single/dual,rows=64/104")
END = "V6Q,END,cases=20,errors=0"
SHAPES = {"dn6":(64,512), "head6":(104,768)}
ARMS = ("h1","i1","i2","h2","h2","i2","i1","h1")
DMEM = {
    "s6": STREAM_DMEM["s6"],
    "d6": (0, 0x120, 0x240, 0x8c0, 0xf40, 0xf60, 288, 1664, 32, 0xfa0, 0xfc0),
}
read = partial(parse, prefix="V6Q")


def timing(c):
    # All four stamps are uint32 CP0 Count. Preserve the guest observations.
    prime,tail,wall = [(c[k]-c["start"]) % 2**32 for k in ("prime_end","tail_start","end")]
    if not 0 < prime < tail < wall < 2**31:
        raise ValueError("invalid V6Q sweep boundaries")
    c.update(prime=prime,body=tail-prime,tail=wall-tail,wall=wall)


def sample(rows, i, name, arm, edge):
    n,cols = SHAPES[name]
    blocks = n*(cols//256)
    c = read(rows,"CASE","case shape mode banks edge rows cols tiles start prime_end tail_start end")
    expected = dict(case=i,shape=name,mode="half" if arm[0]=="h" else "fixed",
                    banks=int(arm[1]),edge=edge,rows=n,cols=cols,tiles=blocks//8)
    if not expected.items() <= c.items():
        raise ValueError(f"wrong V6Q arm, shape or order at {i}")
    timing(c)
    check = read(rows,"CHECK","case raw logits errors guards dmem input")
    if check != dict(case=i,raw=blocks,logits=n,errors=0,guards=0,dmem=0,input=0):
        raise ValueError(f"incorrect V6Q dot or logit checks at {i}")
    c["check"] = check
    return c


def verify(lines):
    rows = deque(lines)
    if len(rows) < 2 or rows.popleft()!=BOOT or rows.popleft()!=PLAN:
        raise ValueError("invalid V6Q build or plan")
    dmem = {kind:placement(rows,kind,prefix="V6Q",placements=DMEM) for kind in DMEM}
    cases = []
    for name in SHAPES:
        for j,arm in enumerate((*ARMS,"i1","i2")):
            c = sample(rows,len(cases),name,arm,int(j>=len(ARMS)))
            c["first_in_shape"] = j==0
            cases.append(c)
    if list(rows) != [END]:
        raise ValueError("incomplete or extra V6Q results")
    return dict(boot=BOOT,plan=PLAN,dmem=dmem,cases=cases,terminal=END,timing_usable=False,
                units="Count, resident inputs with PI idle")


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.23.2

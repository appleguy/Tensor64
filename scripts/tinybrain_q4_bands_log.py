"""Offline decoder for the Q4 band guest's USB text."""
import re

PREFIX = "Q4BG,"
END = "Q4BG,END,cases=12,errors=0,restored=1,ok=1"
PLAN = "Q4BG,PLAN,arms=srw/rws/swr/wrs,rows=241,inputs=23,cols=768,skew=224,pi=0"
BOOT = "Q4BG,BOOT,build=q4band28,memory=8388608,tile=0x80050300,band=0x80036700,map=1"
CASE = re.compile(r"Q4BG,CASE,id=(\d+),arm=([srw]),prep0=(\d+),start=(\d+),end=(\d+),setup=(\d+),work=(\d+),words=5543,errors=0,guards=1,digest=([0-9a-f]{8})")


def verify(lines):
    rows = [line for line in lines if line.startswith(PREFIX)]
    if len(rows) != 15 or rows[0] != BOOT or rows[1] != PLAN or rows[-1] != END:
        raise ValueError("invalid Q4BG envelope")
    cases = []
    for index, (line, arm) in enumerate(zip(rows[2:-1], "srwrwsswrwrs")):
        match = CASE.fullmatch(line)
        if not match:
            raise ValueError("invalid Q4BG case")
        number, actual, prep, start, end, setup, work, digest = match.groups()
        values = tuple(map(int, (number, prep, start, end, setup, work)))
        if values[0] != index or actual != arm or any(value >= 2**32 for value in values):
            raise ValueError("invalid Q4BG case order or counter")
        if (values[2] - values[1]) % 2**32 != values[4] or (values[3] - values[2]) % 2**32 != values[5]:
            raise ValueError("invalid Q4BG timing")
        cases.append(dict(id=index, arm=arm, prep0=values[1], start=values[2],
                          end=values[3], setup=values[4], work=values[5], digest=digest, raw=line))
    if any(case["digest"] != "6b69ff6e" for case in cases):
        raise ValueError("Q4BG output digests disagree")
    return dict(terminal=END, boot=rows[0], plan=rows[1], cases=cases, timing_usable=True)

"""Score the paired Q4S receipt in guest CP0 Count ticks."""

import re


FIXTURE = "tinybrain-q4-issue"
READY = "TBQI,READY,aux=54425149"
START = "TBQI,START,aux=54425149"
END = "TBQI,END,cases=8,bad=0,drain=1,aux=1,resets=0"
ORDER = (0, 1, 1, 0, 1, 0, 0, 1)
WINDOW = re.compile(r"TBQI,W,i=(\d+),arm=(\d+),lo=(\d+),go=(\d+),last=(\d+),hi=(\d+),bad=0")


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [line for line in lines if line.startswith("TBQI,")]
    prefix = [READY, START] if physical else []
    usb = int(physical)
    prefix += [f"TBQI,PLAN,build=tbqi29,usb={usb},hz=46875000,cases=8,packets=16,bytes=28416",
               "TBQI,A,checks=52,integer=18688,output=3328,bad=0"]
    end = END if physical else END.replace("aux=1", "aux=0")
    if len(rows) != len(prefix) + len(ORDER) + 1 or rows[:len(prefix)] != prefix or rows[-1] != end:
        raise ValueError("TBQI incomplete or mismatched run")

    windows = []
    names = ("prep", "project", "drain", "wall")
    for i, (line, arm) in enumerate(zip(rows[len(prefix):-1], ORDER, strict=True)):
        match = WINDOW.fullmatch(line)
        if match is None:
            raise ValueError("TBQI malformed timing window")
        index, actual, *stamps = map(int, match.groups())
        if (index, actual) != (i, arm) or any(t >= 1 << 32 for t in stamps):
            raise ValueError("TBQI wrong arm, index, or Count stamp")
        intervals = [(b - a) % (1 << 32) for a, b in zip(stamps, stamps[1:])]
        wall = sum(intervals)
        if min(intervals) <= 0 or wall >= 1 << 31:
            raise ValueError("TBQI unordered Count window")
        windows.append(dict(zip(names, (*intervals, wall), strict=True), i=i, arm=arm))

    pairs = []
    for first, second in zip(windows[::2], windows[1::2], strict=True):
        q, qi = (second, first) if first["arm"] else (first, second)
        pairs.append({name: qi[name] - q[name] for name in names})
    return dict(physical=physical, terminal=end, hz=46875000, packets_per_case=16,
                packet_bytes=28416, scope="prelanded_batch", windows=windows,
                qi_minus_q_ticks=pairs)


# Author · tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d

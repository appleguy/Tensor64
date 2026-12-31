"""Phase labels shared by the V6 trace exporter and its replay comparison."""
from collections import defaultdict


def phase(op):
    if op.startswith("op "):
        number = int(op.split()[1])
        if 5 <= number <= 8:
            return "expert"
        if number == 9:
            return "head"
    elif " op " in op:
        return phase(op.split(" ",1)[1])
    elif op.endswith("output"):
        return "head"
    elif "experts" in op or op.endswith("chosen"):
        return "expert"
    return "dense"


def elapsed_ms(events, ticks_per_second):
    marks = [(0,0), *((t,v[0]) for t,n,v in events if n == "OP"), (events[-1][0],0)]
    elapsed = defaultdict(float)
    for (a,op),(b,_) in zip(marks,marks[1:]):
        elapsed[phase(f"op {op}")] += (b-a)*1000/ticks_per_second
    return dict(elapsed)

"""Phase labels for V6 and N1 console descriptions, which carry no `phase` field.

Any other description must name each stage's `phase`; an unknown name is an error, never dense.
"""
from collections import defaultdict
import re

DENSE_OPS = {0, 1, 2, 3, 4, 10}

def phase(op):
    if op.startswith("op "):
        number = int(op.split()[1])
        if 5 <= number <= 8:
            return "expert"
        if number == 9:
            return "head"
        if number in DENSE_OPS:
            return "dense"
    elif " op " in op:
        return phase(op.split(" ",1)[1])
    elif op.endswith("output"):
        return "head"
    elif "experts" in op or op.endswith("chosen"):
        return "expert"
    elif re.fullmatch(r"(\d+ )?start|launch \d+", op):
        return "dense"
    raise ValueError(f"no phase known for stage {op!r}: give the stage a 'phase' field")


def elapsed_ms(events, ticks_per_second):
    marks = [(0,0), *((t,v[0]) for t,n,v in events if n == "OP"), (events[-1][0],0)]
    elapsed = defaultdict(float)
    for (a,op),(b,_) in zip(marks,marks[1:]):
        elapsed[phase(f"op {op}")] += (b-a)*1000/ticks_per_second
    return dict(elapsed)

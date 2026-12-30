"""Decode the selected b18 CPU observer and preserve the ordinary receipt."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re


HZ = 46_875_000
CAP = 2048
PHASE = 2
NAMES = (
    "unknown", "attention rows", "attend", "attention residual add", "attention prepare",
    "router weight read", "router dot", "router top four and softmax",
    "native transport", "native copy", "packed action", "HEAD observe",
    "SD descriptor post", "SP wait", "SP DMA envelope",
)
META = re.compile(r"TBDS,CPUMETA,i=2,hz=46875000,open=([01]),done=([01]),"
                  r"base=(\d+),ticks=(\d+),rows=(\d+),drop=(\d+)")
SPAN = re.compile(r"TBDS,CPUSPAN,n=(\d+),k=(\d+),l=(\d+),s=(\d+),t=(\d+),"
                  r"id=(\d+),a=(\d+),b=(\d+),c=(\d+)")
PREFIXES = ("TBDS,CPUMETA,", "TBDS,CPUSPAN,")
PARENTS = {1: "attention remainder", 5: "router read remainder",
           10: "packed action remainder", 14: "SP DMA envelope remainder"}


@dataclass(frozen=True)
class Span:
    n: int
    kind: int
    layer: int
    start: int
    ticks: int
    id: int
    a: int
    b: int
    c: int

    @property
    def stop(self):
        return self.start + self.ticks


def exclusive_segments(spans, ticks):
    """Partition the Count window by the innermost measured bracket."""
    segments = []
    stack = []
    cursor = 0

    def credit(stop):
        nonlocal cursor
        segments.append((cursor, stop, stack[-1] if stack else None))
        cursor = stop

    for span in sorted(spans, key=lambda r: (r.start, -r.stop, -r.n)):
        if not span.ticks:
            continue
        while stack and stack[-1].stop <= span.start:
            credit(stack[-1].stop)
            stack.pop()
        if stack and span.stop > stack[-1].stop:
            raise ValueError("crossing CPU profile spans")
        credit(span.start)
        stack.append(span)
    while stack:
        credit(stack[-1].stop)
        stack.pop()
    credit(ticks)
    return segments


def partition(spans, ticks):
    totals = Counter()
    for start, stop, span in exclusive_segments(spans, ticks):
        kind = span.kind if span else 0
        totals[PARENTS.get(kind, NAMES[kind])] += stop - start
    return dict(totals.most_common())


def dependencies(spans):
    """Only join observed producer identities, using guest Count for both edges."""
    posts = {s.id: s for s in spans if s.kind == 12}
    dma = {s.id: s for s in spans if s.kind == 14}
    native = {}
    waits = []
    copies = []
    for span in spans:
        if span.kind == 11:
            upstream = posts.get(span.id)
            busy = span.a < span.id
            waits.append(dict(span=span.n, ticks=span.ticks, initially_busy=busy,
                              blocker="SD ring HEAD fence" if not span.c else "SD ring drain",
                              producer=upstream.n if upstream and upstream.stop <= span.start else None))
        elif span.kind == 13:
            parent = dma.get(span.id)
            linked = parent and parent.start <= span.start and span.stop <= parent.stop
            busy = (span.c & span.a) != span.b
            waits.append(dict(span=span.n, ticks=span.ticks, initially_busy=busy,
                              blocker="SP DMA completion" if linked else "SP status predicate",
                              producer=parent.n if linked else None))
        elif span.kind == 8:
            key = (span.layer, span.id)
            if key in native:
                raise ValueError("native transport reused a fragment before its copy")
            native[key] = span
        elif span.kind == 9:
            upstream = native.pop((span.layer, span.id), None)
            if upstream is None or upstream.stop > span.start:
                raise ValueError("native copy lacks matching acknowledged transport")
            copies.append(dict(producer=upstream.n, consumer=span.n))
    if native:
        raise ValueError("native transport lacks matching copy")
    return sorted(waits, key=lambda w: -w["ticks"]), copies


def decode(raw):
    """Return ordinary lines and the profile, suitable for existing AP validation."""
    lines = raw.splitlines() if isinstance(raw, str) else list(raw)
    indexes = [i for i, line in enumerate(lines) if line.startswith(PREFIXES)]
    ids = [(i, re.match(r"TBDS,IDS,prefill=-?\d+,steps=(\d+),", line))
           for i, line in enumerate(lines) if line.startswith("TBDS,IDS,")]
    if (not indexes or len(ids) != 1 or not ids[0][1] or not indexes[0] or
            not lines[indexes[0]-1].startswith("TBDS,AP,") or
            indexes != list(range(indexes[0], ids[0][0]))):
        raise ValueError("CPU profile must be contiguous between AP and IDS")
    meta = META.fullmatch(lines[indexes[0]])
    if not meta:
        raise ValueError("invalid CPU profile meta")
    opened, done, base, ticks, rows, drop = map(int, meta.groups())
    steps = int(ids[0][1][1])
    if drop or base >= 2**32 or rows > CAP or rows != len(indexes)-1:
        raise ValueError("CPU profile has lost or invalid rows")
    clean = lines[:indexes[0]] + lines[ids[0][0]:]
    if not steps:
        if any((opened, done, base, ticks, rows)):
            raise ValueError("prefill-only capture must have an empty CPU profile")
        return clean, dict(phase=PHASE, hz=HZ, ticks=0, spans=[], exclusive_ticks={}, waits=[], copies=[])

    phase = [re.match(r"TBDS,PHASE,i=2,ticks=(\d+),", line) for line in clean
             if line.startswith("TBDS,PHASE,i=2,")]
    if (opened != 1 or done != 1 or not rows or not 0 < ticks < 2**32 or
            len(phase) != 1 or not phase[0] or int(phase[0][1]) != ticks):
        raise ValueError("CPU profile must cover the first complete warm Count phase")
    spans = []
    for i in indexes[1:]:
        parsed = SPAN.fullmatch(lines[i])
        if not parsed:
            raise ValueError("invalid CPU span")
        s = Span(*map(int, parsed.groups()))
        if (s.n != len(spans) or not 0 < s.kind < len(NAMES) or s.layer not in (*range(12), 255)
                or not 0 <= s.start <= s.stop <= ticks
                or max(s.id, s.a, s.b, s.c) >= 2**32
                or (s.kind >= 10 and s.layer != 0)):
            raise ValueError("CPU span outside recorded scope")
        spans.append(s)
    for kind in (1, 2, 3, 5, 6, 7):
        if sorted(s.layer for s in spans if s.kind == kind) != list(range(12)):
            raise ValueError(f"missing or repeated layer in {NAMES[kind]}")
    for kind in (4, 8, 9, 10, 11, 12, 13, 14):
        if not any(s.kind == kind for s in spans):
            raise ValueError(f"no observed {NAMES[kind]}")
    waits, copies = dependencies(spans)
    exclusive = partition(spans, ticks)
    return clean, dict(phase=PHASE, hz=HZ, base=base, ticks=ticks, exclusive_ticks=exclusive,
                       waits=waits, copies=copies,
                       spans=[dict(asdict(s), name=NAMES[s.kind]) for s in spans])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("usb_log", type=Path)
    args = parser.parse_args()
    raw = re.sub(rb"(?<=\n)\x00+", b"", args.usb_log.read_bytes()).decode("ascii")
    _, result = decode(raw)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

# Author · tensor64-profiler · Codex GPT-6 · 01a2c64b-e054-7cf0-b0d1-e5e052904cbd

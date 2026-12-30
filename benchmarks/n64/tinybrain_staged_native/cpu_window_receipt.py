"""Decode one bounded first-warm L6 attention or L0 packed window."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import re

try:
    from tinybrain_cpu_profile_log import CAP, HZ, META, NAMES, SPAN, Span, exclusive_segments
except ModuleNotFoundError as error:
    if error.name != "tinybrain_cpu_profile_log":
        raise
    from cpu_profile_receipt import CAP, HZ, META, NAMES, SPAN, Span, exclusive_segments


LABELS = NAMES + ("attention normalization", "projection remainder", "CPU fold",
                  "PI issue", "PI wait", "PI restore", "RSP submit",
                  "projection job setup", "packet use remainder")
PI_LABELS = LABELS + ("PI admission", "PI cache", "PI mapping", "PI arm",
                      "PI issue tail", "PI join admission", "PI join ack",
                      "PI timing restore", "PI join tail")
EXCLUSIVE = {1: "attention remainder", 10: "packed action remainder",
             14: "SP DMA envelope remainder"}


def _pi_steps(spans, packets):
    """Check each split action against its one-based DMA request and enclosing call."""
    actions = defaultdict(list)
    for span in spans:
        if span.kind == 10:
            key = span.id, span.a + 1
            if span.b not in (3, 4) or key not in packets:
                raise ValueError("unexpected PI action")
            # The guest may retry an action before the successful issue or join.
            actions[key, span.b].append(span)
        elif span.kind not in (1, 16, 18, 19, 20, 23) and span.kind < 24:
            raise ValueError("unexpected PI window event")
    for key, parts in packets.items():
        if set(parts) != {18, 19, 20, 23, *range(24, 33)}:
            raise ValueError("missing PI stage")
        issue, restore, use = (parts[k] for k in (18, 20, 23))
        if (issue.ticks or parts[27].stop != issue.start
                or (parts[30].start,parts[31].stop) != (restore.start,restore.stop)
                or parts[28].stop > parts[29].start or parts[32].stop > use.start):
            raise ValueError("PI issue or restore boundary mismatch")
        for opcode, stages in ((3,(24,25,26,27,28)), (4,(29,19,30,31,32))):
            first, last = parts[stages[0]], parts[stages[-1]]
            if (any(parts[a].stop != parts[b].start for a,b in zip(stages,stages[1:]))
                    or not any(a.start <= first.start <= last.stop <= a.stop and a.c == 0
                               for a in actions[key,opcode])):
                raise ValueError("PI stages do not partition their successful action")


def score(spans, phase_ticks, scope):
    labels = PI_LABELS if scope == "pi" else LABELS
    if scope in ("attention","pi"):
        roots = [r for r in spans if r.kind == 1]
        projects = [r for r in spans if r.kind == 16]
        if len(roots) != 1 or sorted(p.id for p in projects) != [1, 2, 3, 4]:
            raise ValueError("attention needs one parent and all four projections")
        start, stop = roots[0].start, roots[0].stop
        if any(not start <= r.start <= r.stop <= stop for r in spans):
            raise ValueError("event outside L6 attention parent")
    else:
        actions = [r for r in spans if r.kind == 10]
        if not actions or {r.id for r in actions} != {6}:
            raise ValueError("packed profile needs action group 6")
        start, stop = min(r.start for r in spans), max(r.stop for r in spans)
        projects = []
    totals, by_role = Counter(), defaultdict(Counter)
    # In the sparse observer restore is exactly the union of ACK and timing restore.
    cuts = [r for r in spans if r.kind != 20] if scope == "pi" else spans
    for left, right, span in exclusive_segments(cuts, phase_ticks):
        delta = min(right, stop) - max(left, start)
        if delta <= 0:
            continue
        label = (EXCLUSIVE.get(span.kind, labels[span.kind]) if span else "outside brackets")
        totals[label] += delta
        for parent in projects:
            share = min(parent.stop, right) - max(parent.start, left)
            if share > 0:
                by_role["QKVO"[parent.id-1]][label] += share

    packets = defaultdict(dict)
    for r in spans:
        if r.kind in (18, 19, 20, 23) or (scope == "pi" and r.kind >= 24):
            slots = packets[r.id, r.a]
            if r.kind in slots:
                raise ValueError("repeated PI or packet use identity")
            slots[r.kind] = r
    if scope == "pi":
        _pi_steps(spans, packets)
    dependencies = []
    for (group, ordinal), items in sorted(packets.items()):
        issue, poll, restore, use = (items.get(k) for k in (18, 19, 20, 23))
        if not issue or not poll or not restore:
            raise ValueError("PI issue, idle, restore identity mismatch")
        if not issue.start <= poll.start <= poll.stop == restore.start:
            raise ValueError("PI bracket ordering")
        if not use or restore.stop > use.start or issue.b != use.b:
            raise ValueError("consumer did not follow restored PI on its landing")
        dependencies.append(dict(group=group, ordinal=ordinal-1, issue=issue.n, poll=poll.n,
                                 restore=restore.n, use=use.n if use else None,
                                 poll_initially_busy=bool(poll.b & 3),
                                 restore_to_use_ticks=use.start-restore.stop if use else None))
    if not dependencies:
        raise ValueError("missing observed PI packet edges")
    if scope in ("attention","pi") and len(dependencies) != 32:
        raise ValueError("L6 attention expects 32 linked Q/K/V/O packets")
    return dict(start=start, stop=stop, exclusive_ticks=dict(totals), exclusive_by_role=by_role,
                pi_dependencies=dependencies,
                spans=[dict(asdict(s), name=labels[s.kind]) for s in spans])


def decode(raw, *, scope="attention"):
    if scope not in ("attention", "packed", "pi"):
        raise ValueError("invalid CPU window scope")
    lines = raw.splitlines() if isinstance(raw, str) else list(raw)
    wire = "JPI" if scope == "pi" else "JCW"
    labels = PI_LABELS if scope == "pi" else LABELS
    rows = [i for i, line in enumerate(lines) if line.startswith((f"TBDS,{wire}META,", f"TBDS,{wire}SPAN,"))]
    ids = [i for i, line in enumerate(lines) if line.startswith("TBDS,IDS,")]
    if (not rows or len(ids) != 1 or not rows[0] or not lines[rows[0]-1].startswith("TBDS,AP,")
            or rows != list(range(rows[0], ids[0]))):
        raise ValueError("CPU window wire must be contiguous after AP before IDS")
    m = META.fullmatch(lines[rows[0]].replace(wire+"META", "CPUMETA", 1))
    if not m:
        raise ValueError("invalid CPU window metadata")
    opened, done, base, ticks, count, drops = map(int, m.groups())
    clean = lines[:rows[0]] + lines[ids[0]:]
    no_warm = ",steps=0," in lines[ids[0]]
    if no_warm and not any((opened, done, base, ticks, count, drops)) and len(rows)==1:
        return clean, dict(scope=scope, hz=HZ, ticks=0, spans=[])
    phase = [re.match(r"TBDS,PHASE,i=2,ticks=(\d+),", line) for line in clean
             if line.startswith("TBDS,PHASE,i=2,")]
    if (opened != 1 or done != 1 or no_warm or drops or count != len(rows)-1 or not 0 < count <= CAP
            or not 0 < ticks < 2**32 or base >= 2**32
            or len(phase) != 1 or not phase[0] or int(phase[0][1]) != ticks):
        raise ValueError("missing, lost, or incomplete warm CPU window")
    spans = []
    for i in rows[1:]:
        s = SPAN.fullmatch(lines[i].replace(wire+"SPAN", "CPUSPAN", 1))
        if not s:
            raise ValueError("malformed CPU window span")
        r = Span(*map(int, s.groups()))
        if (r.n != len(spans) or not 0 < r.kind < len(labels) or not 0 <= r.start <= r.stop <= ticks
                or r.layer != (0 if scope=="packed" else 6)):
            raise ValueError("CPU event outside selected scope")
        spans.append(r)
    return clean, dict(scope=scope, hz=HZ, ticks=ticks, base=base, **score(spans, ticks, scope))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("usb_log", type=Path)
    parser.add_argument("--scope", default="attention", choices=("attention", "packed", "pi"))
    args = parser.parse_args()
    raw = re.sub(rb"(?<=\n)\x00+", b"", args.usb_log.read_bytes()).decode("ascii")
    _, result = decode(raw, scope=args.scope)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

# Author · tensor64-profiler · Codex GPT-6 · 01a2c64b-e054-7cf0-b0d1-e5e052904cbd
